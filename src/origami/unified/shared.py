"""Qualification and serving for a single native skill set. No inference-time skill selection."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import math

from .windows import Capture, ConsolidationWindows
from .equivalence import ReceiverVerification, anchors, confirm
from .tracking import CapabilityTracking, Tracker, measure, rank_nominee, validate
from .balance import POLICIES, update
from .qualification import schedule, transfer_outcomes
from ..evolve.artifacts import write_once
from ..evolve.job import _open, _key, _name, _writer
from ..evolve.episodes import generate, delta
from ..evolve.runtime import ledger
from ..evolve.runtime.reporting import cutoff
from ..evolve.job_io import check_prompts
from ..learning.generative import encode_rows, divergence
from ..learning.trainer import normalize

SCHEMA = "origami.shared/1"


def _ids(net, prompt):
    return (
        _key(("prompt", normalize(prompt))),
        _key(("ids", net.tok.encode(prompt, add_special_tokens=False))),
    )


def _panel(net, panels, seen, *, pairs=True):
    if (
        not isinstance(panels, dict)
        or not panels
        or len(panels) > 12
        or not all(_name(k) for k in panels)
    ):
        raise ValueError("Use 1 to 12 named tasks")
    groups = set()
    data = {}
    for task, rows in panels.items():
        encoded = encode_rows(net.tok, rows, set(), net.cfg, 256)
        if pairs:
            if len(rows) % 2:
                raise ValueError("Use complete opposing pairs")
            divergence(encoded)
            pair_ids = set()
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                if "pair" in a:
                    group = _key(("group", normalize(a["pair"])))
                    if group in pair_ids or group in groups:
                        raise ValueError("Duplicate pair identifier")
                    pair_ids.add(group)
                if a["answer"].strip() == b["answer"].strip() or a.get("pair") != b.get(
                    "pair"
                ):
                    raise ValueError(
                        "Pair members require distinct answers and matching IDs"
                    )
        for row in rows:
            codes = _ids(net, row["prompt"])
            if seen.intersection(codes):
                raise ValueError("Repeated, overlapping or previously audited prompt")
            seen.update(codes)
            if "pair" in row:
                group = _key(("group", normalize(row["pair"])))
                if group in seen:
                    raise ValueError("Scenario reused across splits")
                groups.add(group)
        data[task] = encoded
    seen.update(groups)
    return data


def _validate_pairs(panel, checks):
    for name, rows in panel.items():
        checker = checks[name]
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            for x, y in ((a, b), (b, a)):
                if (
                    checker(x["answer"], x["answer"]) is not True
                    or checker(x["answer"], y["answer"]) is not False
                ):
                    raise ValueError(
                        f"{name}: checker must distinguish both directions"
                    )


def _archive(run, active, events, limit, checks):
    """Only replay complete verified attempts. Never fill a missing side with a label."""
    result = {}
    if not limit:
        return result
    for skill in run.course.spec["skills"]:
        name = skill["name"]
        if name not in active:
            continue
        event = events[active[name]]
        if event["skill"] != name or not event["approved"]:
            raise ValueError("Unapproved replay source")
        admitted = {}
        for step in event["training"]["rounds"]:
            for i, answer in step["new"]:
                # run.verify has independently checked every admission.
                if (
                    i in admitted
                    or not step["review"]["final_pass"][i]
                    or step["review"]["attempts"][i] != answer
                ):
                    raise ValueError("Unverified replay")
                admitted[i] = answer
        pool = skill["practice"]
        rows = []
        for i in range(0, len(pool), 2):
            if i not in admitted or i + 1 not in admitted:
                continue
            if pool[i]["group"] != pool[i + 1]["group"]:
                raise ValueError("Unpaired replay source")
            for j in (i, i + 1):
                if checks[name](pool[j]["answer"], admitted[j]) is not True:
                    raise ValueError("New checker rejected an earlier admission")
                rows.append(dict(prompt=pool[j]["prompt"], answer=admitted[j]))
            if len(rows) == 2 * limit:
                break
        if rows:
            result[name] = rows
    return result


def _compare(rows, outputs, checker):
    flags = []
    for row, y in zip(rows, outputs, strict=True):
        ok = y is not None and checker(row["answer"], y)
        if type(ok) is not bool:
            raise ValueError("A checker must return bool")
        flags.append(ok)
    return flags


def _report(old, new):
    if len(old) != len(new) or not old:
        raise ValueError("Missing matched outcomes")

    def pairs(b):
        return sum(u and v for u, v in zip(b[::2], b[1::2]))

    return dict(
        n=len(old),
        before=sum(old),
        after=sum(new),
        pairs_before=pairs(old),
        pairs_after=pairs(new),
        lost=sum(x and not y for x, y in zip(old, new)),
        gained=sum(y and not x for x, y in zip(old, new)),
    )


def _assess(panel, before, after, checkers):
    return {
        k: _report(
            _compare(v, before[k], checkers[k]), _compare(v, after[k], checkers[k])
        )
        for k, v in panel.items()
    }


def _exact(x, y):
    return x.strip() == y.strip()


def _ask(net, panel, check):
    results = {}
    for k, rows in panel.items():
        check()
        results[k] = generate(net, [r["prompt"] for r in rows])
    check()
    return results


def _rank(measured):
    """Prefer zero regression, then protect the weakest task and break ties by total mastery."""
    losses = sum(v["lost"] for v in measured.values())
    shares = [
        (v["after"] + 2 * v["pairs_after"]) / (2 * v["n"]) for v in measured.values()
    ]
    return -losses, min(shares), math.fsum(shares) / len(shares)


def _reasons(old, skills, routes, guards, floor):
    reasons = []
    for k, s in skills.items():
        if s["lost"]:
            reasons.append(f"{k}: lost prior answers")
        if s["pairs_after"] < cutoff(s["n"] // 2, floor):
            reasons.append(f"{k}: pair floor")
        if k in old and max(s["before"], routes.get(k, {}).get("before", 0)) == 0:
            reasons.append(f"{k}: no established success")
    for k, s in routes.items():
        if s["lost"]:
            reasons.append(f"{k}: lost routed answers")
    for k, s in guards.items():
        if not s["before"] or s["lost"]:
            reasons.append(f"{k}: protection")
    if not any(s["pairs_after"] > s["pairs_before"] for s in skills.values()):
        reasons.append("no complete pair gained")
    return reasons


def _manifest(path, sha256):
    root = Path(path)
    f = root / "manifest.json"
    if root.is_symlink() or ledger.digest(f) != sha256:
        raise ValueError("Unexpected shared manifest")
    data = json.loads(f.read_bytes())
    if data.get("schema") != SCHEMA or data.get("passed") is not True:
        raise ValueError("Unapproved shared adapter")
    if ledger.digest(root / "shared.safetensors") != data["file"]:
        raise ValueError("Shared weights changed")
    return data


def _load(net, path, meta):
    if net.backend != meta["backend"] or net.profile != meta["base"]:
        raise ValueError("Wrong shared receiver")
    if (
        net.fold.load(Path(path) / "shared.safetensors", audit_digest=meta["receipt"])
        != meta["id"]
    ):
        raise ValueError("Shared receiver changed")


@contextmanager
def open_shared(model, path, *, sha256):
    """One mounted adapter for every prompt. The caller retains control of actions."""
    meta = _manifest(path, sha256)
    if model.backend not in ("auto", meta["backend"]):
        raise ValueError("Wrong backend")
    with _open(str(model.path), meta["backend"], meta["settings"]) as net:
        net._runtime_single = True
        _load(net, path, meta)
        active = True

        def answer(prompts):
            if not active:
                raise RuntimeError("Closed shared session")
            check_prompts(prompts)
            return generate(net, prompts)

        try:
            yield answer
        finally:
            active = False


class SharedResult:
    """Private diagnostics, with no deployable weights after a veto."""

    def __init__(self, report, manifest, payload, memory=None):
        self._memory = memory
        self.report = report
        self._manifest = manifest
        self._payload = payload
        self._seal = _key([report, manifest])
        self._digest = _key(report)

    @property
    def sha256(self):
        """Keep separately for offline verification of a private report."""
        return self._digest

    @property
    def passed(self):
        return (
            self._payload is not None
            and self.report.get("passed") is True
            and not self.report.get("reasons")
            and self._manifest.get("passed") is True
            and self._seal == _key([self.report, self._manifest])
        )

    def capability_calibration(
        self,
        *,
        teach,
        development,
        audit,
        protected,
        transfer,
        checkers=None,
        version=None,
    ):
        """Recheck the decision and count prediction errors on actual nominees."""
        from .qualification import verify_decisions
        from .tracking import calibration

        verify_decisions(
            self.report,
            teach,
            development,
            audit=audit,
            protected=protected,
            transfer=transfer,
            checkers=checkers,
            version=version,
            sha256=self.sha256,
        )
        return calibration(self.report, development, checkers or {})

    def equivalence_history(self):
        """Inspect receiver-checked changes, cleared alerts and charged work by step."""
        from .equivalence import history

        if _key(self.report) != self.sha256:
            raise ValueError("Consolidation report changed")
        return history(self.report)

    def capability_work(self):
        """Return the probe share already charged to the fit counters."""
        from .tracking import probe_work

        if _key(self.report) != self.sha256:
            raise ValueError("Consolidation report changed")
        return probe_work(self.report)

    def capability_history(self):
        """Inspect the paired development trajectory without exposing prompts."""
        from .tracking import trajectory

        if _key(self.report) != self.sha256:
            raise ValueError("Consolidation report changed")
        return trajectory(self.report)

    def window_history(self):
        """Return redacted checkpoint choices and development totals."""
        from .windows import history

        if _key(self.report) != self.sha256:
            raise ValueError("Consolidation report changed")
        return history(self.report)

    @property
    def selected_step(self):
        """Optimizer step of the private nomination, even when the audit blocks export."""
        if _key(self.report) != self.sha256:
            raise ValueError("Consolidation report changed")
        trace = self.report["trace"]
        if not trace["rounds"]:
            return None
        epoch = trace["rounds"][trace["selected"] - 1]
        return (
            epoch["window"]["step"]
            if "window" in epoch
            else sum(len(e["steps"]) for e in trace["rounds"][: trace["selected"]])
        )

    @property
    def action(self):
        """Conservative serving choice. Never mounts or promotes anything by itself."""
        if self.passed:
            return "consolidate"
        if (
            self.memory_passed
            and self.report["homeostasis"].get("action") != "preserve"
        ):
            return "memory"
        return "preserve"

    @property
    def memory_passed(self):
        """Separate qualification of the frozen parent with fast memory."""
        return (
            self._memory is not None
            and _key(self.report) == self.sha256
            and self.report["homeostasis"]["memory"]["decision"]["passed"] is True
            and self.report["homeostasis"]["memory"]["bundle"] == _key(self._memory)
        )

    def save_engram(self, path):
        """Write the qualified fast memory. Contains private teaching strings."""
        if not self.memory_passed:
            raise ValueError("Blocked or changed Engram")
        f = write_once(
            path,
            json.dumps(
                self._memory, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode(),
        )
        return ledger.digest(f)

    def write_report(self, path):
        """Write an offline aggregate review without prompts, outputs or model weights."""
        if _key(self.report) != self.sha256:
            raise ValueError("Consolidation report changed")
        from .review import write

        return write(self.report, path)

    def save_verified(self, destination):
        """Write a new immutable bundle. Keep the returned manifest digest separately."""
        if not self.passed:
            raise ValueError("Blocked or changed consolidation")
        root = Path(destination)
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        f = write_once(root / "shared.safetensors", self._payload)
        if ledger.digest(f) != self._manifest["file"]:
            raise ValueError("Changed shared weights")
        manifest = write_once(
            root / "manifest.json",
            json.dumps(self._manifest, sort_keys=True, allow_nan=False).encode(),
        )
        return ledger.digest(manifest)


def _train(
    net,
    bank,
    dev,
    checkers,
    *,
    policy,
    epochs,
    lr,
    seed,
    check,
    norm_cap,
    start,
    cycle=None,
    windows=None,
    old=None,
    witnesses=None,
):
    """No audit rows, reference routes, future queries or protected outcomes enter training."""
    sizes = {k: len(v) // 2 for k, v in bank.items()}
    rounds = []
    original = net.fold.snapshot()
    winner = None
    best = None
    tracking = isinstance(windows, CapabilityTracking)
    if tracking:
        validate(dev, checkers, windows, max(sizes.values()), epochs)
        if isinstance(windows, ReceiverVerification):
            windows.validate_budget(dev, max(sizes.values()), epochs)

            def verify_sample(sample):
                confirm(
                    net, sample, reference, old, windows, check, dev, checkers, start
                )

        else:
            verify_sample = None
        reference = measure(net, witnesses, check)
        if verify_sample:
            reference["accepted"] = anchors(dev, checkers, start)
    opt = net._optimizer()
    for epoch, batches in enumerate(schedule(sizes, epochs, seed)):
        steps = []
        if tracking:
            capture = Tracker(
                windows,
                old,
                epoch * len(batches),
                witnesses,
                reference,
                check,
                verify_sample,
            )
        else:
            capture = Capture(windows, old, epoch * len(batches)) if windows else None
        for index, ids in enumerate(batches, 1):
            check()
            rows = []
            for name, i in ids:
                rows.extend(bank[name][2 * i : 2 * i + 2])
            before = capture.before(net, index) if capture else None
            if cycle is None:
                trace = update(net, rows, policy, opt, lr)
            else:
                guide = cycle.start_batch(ids)
                trace = update(net, rows, policy, opt, lr, guidance=guide)
            if capture:
                capture.observe(net, before, dict(batch=ids, **trace), cycle)
            if cycle is not None:
                if cycle.finish_batch(
                    epoch * len(batches) + index, index == len(batches)
                ):
                    opt = net._optimizer()
            steps.append(dict(batch=ids, **trace))
        norm = net.fold.relative()
        if not math.isfinite(norm) or norm > norm_cap:
            net.fold.restore(original)
            raise ValueError("Consolidated update exceeded the source norm limit")
        window = None
        if capture:
            endpoint, window = capture.choose(net)
            window["end_norm"] = norm
            norm = net.fold.relative()
            if not math.isfinite(norm) or norm > norm_cap:
                raise ValueError("Window exceeded the source norm limit")
        output = _ask(net, dev, check)
        measured = _assess(dev, start, output, checkers)
        key = _rank(measured)
        rounds.append(
            dict(
                epoch=epoch + 1,
                dev=measured,
                norm=norm,
                steps=steps,
                identifier=net.fold.identifier(),
                outputs=output,
            )
        )
        if capture:
            rounds[-1]["window"] = window
            if tracking:
                key = rank_nominee(key, rounds[-1], old, windows.selector)
        if winner is None or key > winner[0]:
            winner = key, epoch + 1
            best = net.fold.snapshot()
        if capture:
            net.fold.restore(endpoint)
            if net.fold.identifier() != window["endpoint"]:
                raise RuntimeError("Window changed training continuation")
    net.fold.restore(best)
    if net.fold.identifier() != rounds[winner[1] - 1]["identifier"]:
        raise RuntimeError("Failed to restore selected epoch")
    return dict(start=start, rounds=rounds, selected=winner[1]), best


def _fit(
    net,
    bank,
    dev,
    checks,
    initial,
    fresh,
    check,
    cycle=None,
    min_pairs=0.5,
    strategy="consolidate",
    **settings,
):
    """Only development examples can choose between inheritance and relearning."""
    original = net.fold.snapshot()
    start = _ask(net, dev, check)
    if cycle is not None:
        action = cycle.prepare(dev, start, checks, min_pairs, strategy)
        if action != "train":
            return (
                dict(start=start, rounds=[], selected=0),
                original,
                original,
                "inherit",
                {},
                {},
            )
    paths = ("inherit", "fresh") if initial == "adaptive" else (initial,)
    trials = {}
    try:
        for key in paths:
            net.fold.restore(original if key == "inherit" else fresh)
            record, candidate = _train(
                net,
                bank,
                dev,
                checks,
                check=check,
                start=start,
                cycle=cycle,
                **settings,
            )
            trials[key] = (record, candidate)

        def rank(key):
            report = trials[key][0]
            return _rank(report["rounds"][report["selected"] - 1]["dev"])

        chosen = max(trials, key=rank)
        trace, best = trials[chosen]
        receipt = {key: v[0] for key, v in trials.items() if key != chosen}
        net.fold.restore(best)
        return (
            trace,
            original,
            best,
            chosen,
            receipt,
            {k: trials[k][1] for k in receipt},
        )
    except BaseException:
        net.fold.restore(original)
        raise


def consolidate(
    run,
    teach,
    development,
    *,
    audit,
    protected,
    observe=None,
    homeostasis=None,
    windows=None,
    strategy="consolidate",
    transfer=None,
    parent=None,
    policy="relational",
    initialization="inherit",
    replay_pairs=0,
    epochs=3,
    lr=0.0003,
    seed=811,
    seconds=1800,
    max_updates=128,
    min_pairs=0.5,
    checkers=None,
    version=None,
):
    """Fit a shared successor from a verified course. Only a qualified branch can be exported."""
    if (
        policy not in POLICIES
        or initialization not in ("inherit", "fresh", "adaptive")
        or type(replay_pairs) != int
        or not 0 <= replay_pairs <= 32
        or type(epochs) != int
        or not 1 <= epochs <= 12
        or type(seed) != int
        or not 0 <= seed < 2**32
        or type(max_updates) != int
        or not 1 <= max_updates <= 4096
        or type(seconds) != int
        or not 1 <= seconds <= 86400
        or type(lr) not in (float, int)
        or not 0 < lr <= 0.01
        or type(min_pairs) not in (float, int)
        or not 0 < min_pairs <= 1
    ):
        raise ValueError("Invalid consolidation settings")
    if strategy not in ("consolidate", "auto", "memory") or (
        homeostasis is None and strategy != "consolidate"
    ):
        raise ValueError("Unsupported consolidation strategy")
    if homeostasis is not None:
        from .homeostasis import Homeostasis, Cycle

        if (
            not isinstance(homeostasis, Homeostasis)
            or transfer is None
            or (strategy == "memory" and homeostasis.mode != "engram")
            or parent is None
            or initialization != "inherit"
            or policy != "relational"
        ):
            raise ValueError(
                "Homeostasis requires a verified shared parent and inherited relational training"
            )
    if windows is not None and (
        not isinstance(windows, (ConsolidationWindows, CapabilityTracking))
        or parent is None
        or initialization != "inherit"
        or policy != "relational"
        or transfer is None
        or strategy == "memory"
    ):
        raise ValueError(
            "Windows require inherited relational training and transfer checks"
        )
    if checkers is None:
        checkers = {}
        version = "exact-v1"
    if (
        not isinstance(version, str)
        or not version.strip()
        or not isinstance(checkers, dict)
    ):
        raise ValueError("Version all trusted checkers")
    if (
        not isinstance(teach, dict)
        or not isinstance(development, dict)
        or not 2 <= len(development) <= 12
        or not set(teach) <= set(development)
        or not all(_name(k) for k in development)
    ):
        raise ValueError("Supply 2–12 paired skills")
    keys = set(development)
    if (
        not all(isinstance(p, dict) and set(p) == keys for p in (development, audit))
        or (
            observe is not None
            and (not isinstance(observe, dict) or set(observe) != keys)
        )
        or (
            transfer is not None
            and (not isinstance(transfer, dict) or set(transfer) != keys)
        )
        or not isinstance(protected, dict)
        or keys.intersection(protected)
        or not set(checkers) <= keys
        or not all(callable(v) for v in checkers.values())
    ):
        raise ValueError(
            "Supply every skill on each split and separate protected tasks"
        )
    checks = {k: checkers.get(k, _exact) for k in keys}
    start = perf_counter()

    def clock():
        if perf_counter() - start > seconds:
            raise TimeoutError("Consolidation time limit")

    runtime = run.runtime
    with _writer(runtime.root):
        run.verify()
        state, events = ledger.load(runtime.root)
        active = state["active"]
        binding = state["binding"]
        if (
            not active
            or active != run._active
            or not set(active) <= keys
            or any(events[k]["run"] != run._binding for k in active.values())
        ):
            raise ValueError("Use every active skill from this unchanged course")
        if runtime.backend not in ("auto", binding["backend"]):
            raise ValueError("Wrong backend")
        required_protection = set()
        for row in run.course.spec["protected"]:
            group = row["group"]
            if group.startswith("protect-") and group.rpartition("-")[2].isdecimal():
                required_protection.add(group[8:].rsplit("-", 1)[0])
        if not required_protection <= set(protected):
            raise ValueError(
                "Supply fresh controls for each registered protection family"
            )
        archive = _archive(run, active, events, replay_pairs, checks)
        if set(teach) | set(archive) != keys:
            raise ValueError("Need teaching pairs or verified replay for every skill")
        cfg = binding["settings"]
        native = [
            k
            for k, e in events.items()
            if k in active.values() and e["method"] == "native"
        ]
        if not native:
            raise ValueError("Need an approved native starting adapter")
        with _open(runtime.model, binding["backend"], cfg) as net:
            if net.profile != binding["base"]:
                raise ValueError("Wrong base model")
            net._runtime_single = True
            work = dict(net.work)
            source = _key([run._binding, active])
            seen = {v for e in events.values() for v in e["seen"]}
            for row in run.course.spec["protected"]:
                seen.update(_ids(net, row["prompt"]))
            for s in run.course.spec["skills"]:
                for role in ("dev", "practice", "teach", "test", "probe"):
                    for row in s[role]:
                        seen.update(_ids(net, row["prompt"]))
            fresh = net.fold.snapshot() if initialization != "inherit" else None
            old = set(active)
            lineage = []
            targets = {}
            if parent is None:
                ledger.mount(runtime.root, net, events[native[-1]])
            else:
                path, digest = parent
                prior = _manifest(path, digest)
                if (
                    prior["source"] != source
                    or not set(prior["skills"]) <= keys
                    or not prior.get("protected")
                    or not set(prior["protected"]) <= set(protected)
                    or prior["version"] != version
                ):
                    raise ValueError(
                        "Parent needs its original course, checker and all earlier skills"
                    )
                _load(net, path, prior)
                seen.update(prior["reserved"])
                old.update(prior["skills"])
                targets.update(prior["targets"])
                lineage = prior["lineage"] + [digest]
                if len(lineage) > 32:
                    raise ValueError("Too many stages")
            if windows is not None and not old < keys:
                raise ValueError("Windows need at least one new skill")
            original_id = net.fold.identifier()
            before_teach = set(seen)
            bank = _panel(net, teach, seen) if teach else {}
            if archive:
                for key, rows in _panel(net, archive, set()).items():
                    bank.setdefault(key, []).extend(rows)
            _validate_pairs(teach, checks)
            _validate_pairs(archive, checks)
            for task, rows in teach.items():
                for row in rows:
                    binding_key = _key([task, row["answer"]])
                    for code in _ids(net, row["prompt"]):
                        if targets.setdefault(code, binding_key) != binding_key:
                            raise ValueError(
                                "Conflicting skill or answer for an earlier teaching prompt"
                            )
            trained = seen - before_teach
            if parent is not None:
                trained.update(prior["trained"])
                seen.update(prior["trained"])
            if (
                strategy != "memory"
                and (2 if initialization == "adaptive" else 1)
                * epochs
                * max(len(v) // 2 for v in bank.values())
                > max_updates
            ):
                raise ValueError("Update budget exceeded")
            reserved = set()
            witnesses = None
            for panel in (development, audit, protected, transfer):
                if panel is None:
                    continue
                earlier = set(seen)
                encoded = _panel(net, panel, seen, pairs=panel is not protected)
                if panel is development:
                    witnesses = encoded
                reserved.update(seen - earlier)
            if observe is not None:
                tests = {}
                for name, texts in observe.items():
                    if not isinstance(texts, list) or not 1 <= len(texts) <= 256:
                        raise ValueError("Use 1 to 256 unlabeled prompts per task")
                    net._prompts(texts, set())
                    for text in texts:
                        codes = _ids(net, text)
                        if seen.intersection(codes):
                            raise ValueError("Overlapping external prompt")
                        reserved.update(codes)
                        seen.update(codes)
                    tests[name] = [dict(prompt=q) for q in texts]
                observe = tests
            if parent is not None:
                reserved.update(prior["reserved"])
            if transfer is not None:
                if any(len(rows) % 4 for rows in transfer.values()):
                    raise ValueError("Transfer needs complete groups of four")
            _validate_pairs(development, checks)
            cycle = None
            if homeostasis is not None:
                text = {k: [*teach.get(k, []), *archive.get(k, [])] for k in bank}
                cycle = Cycle(homeostasis, net, old, bank, text, witnesses, clock)
            trace, original, best, chosen_start, alternatives, shadows = _fit(
                net,
                bank,
                development,
                checks,
                initial=initialization,
                cycle=cycle,
                windows=windows,
                old=old,
                witnesses=witnesses,
                min_pairs=min_pairs,
                strategy=strategy,
                fresh=fresh,
                policy=policy,
                epochs=epochs,
                lr=lr,
                seed=seed,
                check=clock,
                norm_cap=cfg["max_norm"],
            )
            selected = net.fold.identifier()
            proposal = _ask(net, audit, clock)
            guard = _ask(net, protected, clock)
            extra = None
            if transfer is not None:
                extra = dict(inputs=_key(transfer), after=_ask(net, transfer, clock))
            net.fold.restore(original)
            skipped = not trace["rounds"]
            previous = proposal if skipped else _ask(net, audit, clock)
            previous_guard = guard if skipped else _ask(net, protected, clock)
            if extra is not None:
                extra["before"] = (
                    extra["after"] if skipped else _ask(net, transfer, clock)
                )
            base_guard = {
                k: generate(net, [x["prompt"] for x in v], original=True)
                for k, v in protected.items()
            }

            def named_answers(panel):
                outputs = {}
                for k, key in active.items():
                    clock()
                    outputs[k] = ledger.predict(
                        runtime.root, net, events[key], [x["prompt"] for x in panel[k]]
                    )
                return outputs

            routed = named_answers(audit)
            if extra is not None:
                extra["routed"] = named_answers(transfer)
                extra.update(
                    transfer_outcomes(
                        transfer,
                        extra["before"],
                        extra["after"],
                        extra["routed"],
                        checks,
                        old,
                    )
                )
            net.fold.restore(best)
            if net.fold.identifier() != selected:
                raise RuntimeError("Changed selected adapter")
            _validate_pairs(audit, checks)
            scores = _assess(audit, previous, proposal, checks)
            routes = _assess({k: audit[k] for k in active}, routed, proposal, checks)
            controls = {k: _exact for k in protected}
            guards = _assess(protected, base_guard, guard, controls)
            prior_guards = _assess(protected, previous_guard, guard, controls)
            reasons = _reasons(old, scores, routes, guards, min_pairs)
            reasons.extend(
                f"{k}: prior protection" for k, v in prior_guards.items() if v["lost"]
            )
            if extra is not None:
                reasons.extend(extra["reasons"])
            status = not reasons
            report = dict(
                initialization=initialization,
                selected_start=chosen_start,
                alternatives=alternatives,
                replayed={k: len(v) // 2 for k, v in archive.items()},
                archive_hash=_key(archive),
                policy=policy,
                epochs=0 if skipped else epochs,
                lr=lr,
                seed=seed,
                min_pairs=min_pairs,
                max_updates=max_updates,
                norm_cap=cfg["max_norm"],
                source=source,
                lineage=lineage,
                initial=original_id,
                previous_skills=sorted(old),
                chosen=selected,
                skills=sorted(keys),
                trace=trace,
                scores=scores,
                routes=routes,
                guards=guards,
                prior_guards=prior_guards,
                transfer=extra,
                before=previous,
                after=proposal,
                routed=routed,
                base_guard=base_guard,
                guard=guard,
                previous_guard=previous_guard,
                passed=status,
                reasons=reasons,
                input_hash=_key([teach, development, audit, protected, version]),
                work=delta(net, work),
                seconds=perf_counter() - start,
            )
            if windows:
                report["windows"] = asdict(windows)
            memory = None
            if cycle is not None:
                memory = cycle.qualify(
                    report, audit, protected, transfer, checks, observe
                )
                report["homeostasis"] = cycle.log
                cycle.log["events"].append("consolidate" if status else "preserve")
                if net.fold.identifier() != selected:
                    raise RuntimeError("Fast memory modified the adapter")
            payload = meta = None
            if status:
                receipt = _key(report)
                with TemporaryDirectory() as tmp:
                    f = Path(tmp) / "shared.safetensors"
                    net.fold.export(f, audit_digest=receipt)
                    net.fold.restore(original)
                    if net.fold.load(f, audit_digest=receipt) != selected:
                        raise RuntimeError("Invalid serialized revision")
                    if (
                        _ask(net, audit, clock) != proposal
                        or _ask(net, protected, clock) != guard
                        or (
                            extra is not None
                            and _ask(net, transfer, clock) != extra["after"]
                        )
                    ):
                        raise RuntimeError("Reload changed answers")
                    payload = f.read_bytes()
                    meta = dict(
                        schema=SCHEMA,
                        passed=True,
                        source=source,
                        version=version,
                        protected=sorted(protected),
                        skills=sorted(keys),
                        base=net.profile,
                        backend=net.backend,
                        settings=cfg,
                        id=selected,
                        receipt=receipt,
                        file=ledger.digest(f),
                        reserved=sorted(reserved),
                        trained=sorted(trained),
                        targets=targets,
                        lineage=lineage,
                    )
            # An optional, predeclared external panel can never change promotion.
            # Always report its shadow results, including rejected proposals.
            if observe is not None:
                report["observation"] = _ask(net, observe, clock)
                net.fold.restore(original)
                report["reference"] = (
                    report["observation"] if skipped else _ask(net, observe, clock)
                )
                if cycle is not None:
                    cycle.observe(report, observe)
                if shadows:
                    report["counterfactual"] = {}
                    for name, values in shadows.items():
                        net.fold.restore(values)
                        report["counterfactual"][name] = _ask(net, observe, clock)
            net.fold.restore(original)
            if net.fold.identifier() != original_id:
                raise RuntimeError("Restoration failed")
            clock()
            report.update(total_work=delta(net, work), elapsed=perf_counter() - start)
            result = SharedResult(report, meta, payload, memory)
            from .qualification import verify_decisions

            verify_decisions(
                report,
                teach,
                development,
                audit=audit,
                protected=protected,
                checkers=checkers,
                version=version,
                sha256=result.sha256,
                transfer=transfer,
            )
            clock()
            return result
