"""Versioned local Evolve sessions. The development ledger is sealed before audit."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import replace
from copy import deepcopy
from .engine import Evolve, EvolveConfig
from .inheritance import diagnostics
from .episodes import (
    generate,
    assess,
    baseline,
    encode,
    fit,
    history_choice,
    predict,
    prefix,
    value,
    delta,
    EXPERTS,
    TREATMENTS,
    divergence,
)
from .verification import equivalent
from ..learning.trainer import normalize

DEFAULTS = dict(
    seed=42,
    rounds=3,
    steps=10,
    batch=8,
    rank=8,
    depth=4,
    lr=0.001,
    tokens=12,
    context=1024,
    stop="line",
    max_norm=0.09,
    min_accuracy=0.75,
    min_pairs=0.6,
    mode="auto",
    seconds=3600,
    weight_gb=6,
    max_updates=8192,
    max_forced_loss=None,
)
LIMITS = dict(
    seed=(0, 2**32 - 1),
    rounds=(1, 12),
    steps=(1, 256),
    batch=(4, 32),
    rank=(1, 64),
    depth=(1, 16),
    tokens=(2, 512),
    context=(32, 2048),
    seconds=(1, 86400),
    weight_gb=(1, 64),
    max_updates=(0, 100000),
)
FROZEN = ("preserve", "prompt", "calibrate")


def _key(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _save(path, data):
    blob = json.dumps(
        data, sort_keys=True, allow_nan=False, ensure_ascii=False
    ).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _read(path):
    return json.loads(path.read_bytes())


def _name(x):
    return isinstance(x, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", x)


def _validate(spec):
    if isinstance(spec, dict) and spec.get("schema") == "origami.job/2":
        from .continual import validate

        return validate(spec)
    if (
        not isinstance(spec, dict)
        or set(spec) - {"schema", "settings", "skills", "protected"}
        or spec.get("schema") != "origami.job/1"
    ):
        raise ValueError("Expected origami.job/1")
    if not isinstance(spec.get("settings", {}), dict):
        raise ValueError("Settings must be a mapping")
    cfg = {**DEFAULTS, **spec.get("settings", {})}
    if set(cfg) != set(DEFAULTS) or cfg["mode"] not in (
        "auto",
        "study",
        "supervised",
        "recursive",
        "history",
        "transfer",
    ):
        raise ValueError("Unknown settings or mode")
    for k, (lo, hi) in LIMITS.items():
        if type(cfg[k]) is not int or not lo <= cfg[k] <= hi:
            raise ValueError("Invalid " + k)
    for k, lo, hi in [
        ("lr", 1e-7, 0.01),
        ("max_norm", 0, 1),
        ("min_pairs", 0, 1),
        ("min_accuracy", 0, 1),
    ]:
        if type(cfg[k]) not in (int, float) or not lo <= cfg[k] <= hi:
            raise ValueError("Invalid " + k)
    if cfg["max_forced_loss"] is not None and (
        type(cfg["max_forced_loss"]) is not int or cfg["max_forced_loss"] < 0
    ):
        raise ValueError("Invalid forced loss limit")
    if (
        cfg["batch"] % 2
        or cfg["stop"] not in ("line", "eos")
        or cfg["tokens"] >= cfg["context"]
    ):
        raise ValueError("Invalid batch, context or stop rule")
    skills = spec.get("skills")
    if not isinstance(skills, list) or not 1 <= len(skills) <= 64:
        raise ValueError("Use 1–64 ordered skills")
    names = set()
    groups = set()
    prompts = set()

    def rows(items, minimum, kind, where):
        if (
            not isinstance(items, list)
            or len(items) % 2
            or not minimum <= len(items) <= 8192
        ):
            raise ValueError(f"{where}: Use complete adjacent pairs, up to 8192 rows")
        for i, row in enumerate(items):
            label = str(row.get("group", "?"))[:80] if isinstance(row, dict) else "?"
            at = f"{where} row {i+1}, group {label!r}"
            if (
                not isinstance(row, dict)
                or set(row) != {"prompt", "answer", "group"}
                or not all(
                    isinstance(x, str) and x.strip() and len(x) <= 32768
                    for x in row.values()
                )
            ):
                raise ValueError(f"{at}: Provide prompt, answer and group")
            key = normalize(row["prompt"])
            group = normalize(row["group"])
            if key in prompts or (i % 2 == 0 and group in groups):
                raise ValueError(f"{at}: Overlapping prompt or group")
            if i % 2 and (
                group != normalize(items[i - 1]["group"])
                or equivalent(kind, items[i - 1]["answer"], row["answer"])
            ):
                raise ValueError(
                    f"{at}: Each pair needs a shared group and distinct outcomes"
                )
            if not equivalent(kind, row["answer"], row["answer"]):
                raise ValueError(f"{at}: Invalid reference")
            prompts.add(key)
            groups.add(group)

    rows(spec.get("protected"), 2, "exact", "protected")
    for s in skills:
        if (
            not isinstance(s, dict)
            or set(s)
            - {"name", "depends", "verifier", "teach", "practice", "dev", "test"}
            or "verifier" not in s
            or not _name(s.get("name"))
            or s["name"] in names
        ):
            raise ValueError("Use distinct portable skill names")
        deps = s.get("depends", [])
        if not isinstance(deps, list) or any(
            not _name(x) or x not in names for x in deps
        ):
            raise ValueError(f"{s['name']}: Dependencies must name earlier skills")
        names.add(s["name"])
        for role in ["teach", "practice", "dev", "test"]:
            rows(
                s.get(role),
                dict(teach=4, practice=0, dev=2, test=2)[role],
                s["verifier"],
                f"{s['name']} {role}",
            )
    return cfg


def _open(model, backend, cfg):
    net = Evolve(
        model,
        config=EvolveConfig(
            **{
                k: cfg[k]
                for k in (
                    "lr",
                    "rounds",
                    "steps",
                    "batch",
                    "tokens",
                    "rank",
                    "depth",
                    "seed",
                    "stop",
                )
            },
            candidates=0,
        ),
        backend=backend,
        max_weight_gb=cfg["weight_gb"],
    )
    try:
        net.cfg = replace(
            net.cfg,
            max_length=min(
                cfg["context"], getattr(net, "job_context", net.cfg.max_length)
            ),
        )
    except Exception:
        net.close()
        raise
    return net


def _preflight(net, spec):
    seen = set()
    maximum = 0
    for skill in [dict(teach=spec["protected"]), *spec["skills"]]:
        for role in ("teach", "practice", "dev", "test"):
            if not skill.get(role):
                continue
            rows = encode(net, skill[role])
            for i, (q, y, *_) in enumerate(rows):
                if tuple(q) in seen:
                    raise ValueError("Tokenized overlap")
                seen.add(tuple(q))
                maximum = max(maximum, len(y))
                if i % 2:
                    divergence(rows[i - 1 : i + 1])
            if "name" in skill and role != "teach":
                for j in range(0, len(rows), 512):
                    net._prompts(
                        [prefix(skill) + r["prompt"] for r in skill[role][j : j + 512]],
                        None,
                    )
    # Forced cross-skill stress also requires room for the longest other prompt.
    longest = max(map(len, seen))
    for skill in spec["skills"]:
        overhead = len(net.tok.encode(prefix(skill), add_special_tokens=False))
        if overhead + longest + net.cfg.tokens > net.cfg.max_length:
            raise ValueError(
                "Prompt demonstration plus stress case exceeds context. Shorten teaching examples or increase context."
            )
    if spec.get("schema") == "origami.job/2":
        from .continual import probe_preflight

        maximum = max(maximum, probe_preflight(net, spec, seen))
    return dict(
        rows=len(seen),
        longest_answer=maximum,
        context=net.cfg.max_length,
        parameters=net.fold.count,
    )


def _eligible(report, cfg):
    return (
        report["correct"] >= report["n"] * cfg["min_accuracy"]
        and 2 * report["both"] >= report["n"] * cfg["min_pairs"]
    )


def _develop(net, base, skill, history, cfg, folder, checker, check):
    if "review_budget" in cfg:
        from .continual import develop

        return develop(net, base, skill, history, cfg, folder, checker, check)
    # Deliberately take no test rows. A common incumbent and frozen
    # measurements keep the candidate comparison paired.
    net.fold.restore(base)
    arms = {}
    choice, estimates = history_choice(history)
    for method in FROZEN:
        check()
        arms[method] = baseline(net, skill, skill["dev"], method, checker)
    winner = max(FROZEN, key=lambda k: value(arms[k]["dev"]))
    mode = cfg["mode"]
    if mode == "study":
        menu = list(TREATMENTS)
    elif mode in ("recursive", "supervised"):
        menu = [mode]
    elif mode == "transfer":
        menu = ["supervised", "recursive", "warm"]
    elif mode == "history":
        menu = [choice]
    elif _eligible(arms[winner]["dev"], cfg):
        menu = []
    else:
        menu = list(dict.fromkeys(["supervised", choice, "recursive"]))
    parent = next((event for event in reversed(history) if event["transfer"]), None)
    if parent is None and "warm" in menu:
        menu.remove("warm")
    for method in menu:
        check(cfg["steps"] * cfg["rounds"])
        net.fold.restore(base)
        if method == "warm":
            _mount(net, folder, parent, parent["transfer"])
        teacher = skill["teach"][:2]
        if method == "warm":
            teacher = parent["replay"]
        arm = fit(
            net, skill, method, cfg, teacher, checker, check, arms.get("recursive")
        )
        arm["binding"] = _key(
            [skill["name"], net.profile, method, arm["dev"], arm["effective_norm"]]
        )
        path = folder / (arm["binding"] + ".safetensors")
        if not path.exists():
            net.fold.export(path, audit_digest=arm["binding"])
        from .artifacts import digest

        arm["id"] = digest(net.fold.snapshot(), net.fold.meta)
        if net.fold.load(path, audit_digest=arm["binding"]) != arm["id"]:
            raise ValueError("Checkpoint failed round trip")
        arm["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        arms[method] = arm
    eligible = [k for k, a in arms.items() if _eligible(a["dev"], cfg)]
    chosen = max(["preserve", *eligible], key=lambda k: value(arms[k]["dev"]))
    trained = [
        k
        for k in menu
        if k in eligible and any(z["promoted"] for z in arms[k]["rounds"])
    ]
    transfer = max(trained, key=lambda k: value(arms[k]["dev"])) if trained else None
    replay = skill["teach"][:2]
    if transfer:
        archive = {i: y for round in arms[transfer]["rounds"] for i, y in round["new"]}
        for j in range(0, len(skill["practice"]), 2):
            if j in archive and j + 1 in archive:
                candidate = [
                    dict(skill["practice"][i], answer=archive[i]) for i in (j, j + 1)
                ]
                if candidate[0]["answer"] != candidate[1]["answer"]:
                    replay = candidate
                    break
    return dict(
        name=skill["name"],
        arms=arms,
        order=list(arms),
        selected=chosen,
        transfer=transfer,
        replay=replay,
        history_choice=choice,
        estimates=estimates,
        warm_parent=parent["name"] if parent and "warm" in menu else None,
    )


def _mount(net, folder, event, name):
    if name in FROZEN:
        return
    arm = event["arms"][name]
    if not re.fullmatch("[a-f0-9]{64}", arm["binding"]):
        raise ValueError("Invalid binding")
    if (
        net.fold.load(
            folder / (arm["binding"] + ".safetensors"), audit_digest=arm["binding"]
        )
        != arm["id"]
    ):
        raise ValueError("Mismatched skill checkpoint")


def _audit(net, base, folder, skills, events, protected, cfg, verifiers, check):
    # All choices are locked. A failed candidate cannot trigger another selection.
    net.fold.restore(base)
    gold = [r["answer"].strip() for r in protected]
    origin = generate(net, [r["prompt"] for r in protected], original=True)
    baseline_ok = [x == y for x, y in zip(origin, gold)]
    released = {}
    results = []
    old = []
    for skill, event in zip(skills, events, strict=True):
        name = skill["name"]
        checker = verifiers.get(name)
        chosen = event["selected"]
        arms = {}
        times = {}
        for method in event["arms"]:
            if cfg["mode"] not in ("study", "benchmark") and method not in (
                "preserve",
                chosen,
            ):
                continue
            check()
            net.fold.restore(base)
            _mount(net, folder, event, method)
            tick = time.perf_counter()
            if "review_budget" in cfg and checker and method == "preserve":
                if any(
                    checker(r["prompt"], r["answer"]) is not True for r in skill["test"]
                ):
                    raise ValueError("Checker rejects a qualification reference")
            preds = predict(net, skill, skill["test"], method)
            times[method] = time.perf_counter() - tick
            arms[method] = assess(skill, skill["test"], preds, checker)
        net.fold.restore(base)
        _mount(net, folder, event, chosen)
        forced = predict(net, skill, protected, chosen)
        damage = sum(ok and x != y for ok, x, y in zip(baseline_ok, forced, gold))
        # Verify rerouting by actually mounting each previously approved skill.
        losses = {}
        for prior, earlier, answers in old:
            key = prior["name"]
            _mount(net, folder, earlier, earlier["selected"])
            pred = predict(net, prior, prior["test"], earlier["selected"])
            if pred != answers:
                raise ValueError("Prior skill changed after remount")
            _mount(net, folder, event, chosen)
            stress = predict(net, skill, prior["test"], chosen)
            originally = assess(prior, prior["test"], answers, verifiers.get(key))
            after = assess(prior, prior["test"], stress, verifiers.get(key))
            losses[key] = dict(
                before=originally["correct"],
                forced=after["correct"],
                outputs=stress,
                lost=sum(
                    x and not y for x, y in zip(originally["flags"], after["flags"])
                ),
            )
        candidate = arms[chosen]
        before = arms["preserve"]
        reasons = []
        if not _eligible(candidate, cfg):
            reasons.append("held-out floor")
        if (
            candidate["correct"] <= before["correct"]
            or candidate["both"] < before["both"]
        ):
            reasons.append("no verified improvement")
        if not any(baseline_ok):
            reasons.append("no protected baseline")
        if any(dep not in released for dep in skill.get("depends", [])):
            reasons.append("unavailable dependency")
        if (
            "max_forced_loss" in cfg
            and cfg["max_forced_loss"] is not None
            and (
                damage + sum(r["lost"] for r in losses.values())
                > cfg["max_forced_loss"]
            )
        ):
            reasons.append("forced interference")
        if "review_budget" in cfg:
            from .continual import harm

            if harm(skill, candidate) > cfg["max_harm"]:
                reasons.append("harm budget")
            if (
                sum(x and not y for x, y in zip(before["flags"], candidate["flags"]))
                > cfg["max_lost"]
            ):
                reasons.append("previously correct answers lost")
        extra = {}
        if "incumbent" in skill:
            from .continual import compare_incumbent

            extra = compare_incumbent(skill, candidate, cfg, checker)
            if not extra["beats_incumbent"]:
                reasons.append("incumbent retained")
        if not reasons:
            released[name] = chosen
            old.append((skill, event, candidate["outputs"]))
        results.append(
            dict(
                name=name,
                selected=chosen,
                accepted=not reasons,
                reasons=reasons,
                arms=arms,
                seconds=times,
                forced_protected=forced,
                forced_lost=damage,
                prior=losses,
                **extra,
            )
        )
    check()
    if generate(net, [r["prompt"] for r in protected], original=True) != origin:
        raise ValueError("Bypassed model changed during the final audit")
    return dict(
        skills=results,
        protected=origin,
        protected_correct=sum(baseline_ok),
        released=released,
    )


@contextmanager
def _writer(out):
    try:
        import fcntl
    except ImportError:
        fcntl = None
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if out.is_symlink() or (out / "writer.lock").is_symlink():
        raise ValueError("Use a private directory without symlinked locks")
    with (out / "writer.lock").open("a") as lock:
        try:
            if fcntl is None:
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Job is already running") from exc
        yield


def _commit(path, record):
    body = deepcopy(record)
    body.pop("stamp", None)
    _save(path, dict(body, stamp=_key(body)))


def _load(path):
    obj = _read(path)
    stamp = obj.pop("stamp")
    if stamp != _key(obj):
        raise ValueError("Changed job record")
    return obj


class EvolveJob:
    """A local skill sequence. All files in the run directory are private."""

    def __init__(self, spec, *, verifiers=None, verifier_versions=None):
        self.spec = deepcopy(spec)
        self.settings = _validate(self.spec)
        self.verifiers = dict(verifiers or {})
        if not set(self.verifiers) <= {
            s["name"] for s in self.spec["skills"]
        } or not all(map(callable, self.verifiers.values())):
            raise ValueError("Use named verifier callbacks")
        self.versions = dict(verifier_versions or {})
        if self.versions.keys() != self.verifiers.keys() or not all(
            isinstance(x, str) and x.strip() for x in self.versions.values()
        ):
            raise ValueError("Pin verifier_versions for each custom verifier")
        self.fingerprint = _key(self.spec)

    @classmethod
    def continual(cls, rows, *, kinds, settings=None, **kw):
        """Build a v6 job from split rows, a JSONL file or a Dataset."""
        from .continual import compile_task

        return cls(compile_task(rows, kinds, settings), **kw)

    @classmethod
    def from_feedback(cls, items, *, kinds, settings=None, probe=None, **kw):
        """Map verified paired corrections and scenario logs into a continual job."""
        from .continual import from_feedback

        return cls.continual(
            from_feedback(items, probe), kinds=kinds, settings=settings, **kw
        )

    def archive(self, out, destination):
        """Create a private training history, separate from the serving export."""
        from .continual import archive

        return archive(self, Path(out), Path(destination))

    def report(self, out):
        from .job_cli import summary

        return summary(self, out)

    @classmethod
    def from_rows(cls, rows, *, kinds, settings=None, **kw):
        """Compile a stream of paired, explicitly split records, including HF Dataset rows."""
        from .job_io import compile_rows

        return cls(compile_rows(rows, kinds, settings), **kw)

    @classmethod
    def from_jsonl(cls, path, **kw):
        with Path(path).open(encoding="utf-8") as stream:
            return cls.from_rows((json.loads(line) for line in stream), **kw)

    def save(self, path):
        from .artifacts import write_once

        return write_once(
            path,
            json.dumps(
                self.spec, ensure_ascii=False, allow_nan=False, indent=2
            ).encode(),
        )

    def export(self, out, destination):
        """Write enabled routes only. Prompt and frozen receivers require teaching examples."""
        from .job_io import package

        return package(self, out, destination)

    @staticmethod
    def open_bundle(model, directory, *additional):
        from .job_io import load_bundle

        return load_bundle(model, directory, *additional)

    def status(self, out):
        root = Path(out)
        result = self.inspect()
        if not (root / "journal.json").exists():
            return dict(result, phase="new", completed=0)
        j = _load(root / "journal.json")
        if j["binding"]["job"] != self.fingerprint:
            raise ValueError("Wrong job")
        return dict(
            result,
            phase=j["phase"],
            completed=len(j["events"]),
            work=j["work"],
            elapsed=j["elapsed"],
            choices=[
                dict(
                    skill=a["name"],
                    selected=a["selected"],
                    prior=a["history_choice"],
                    **(
                        {
                            "review": a["decisions"]["full"],
                            "parents": a["parents"],
                            "carry": a["arms"]["full"].get("carry"),
                            "forecast": diagnostics(a["arms"]["full"].get("forecast")),
                        }
                        if "decisions" in a
                        else {}
                    ),
                    dev={
                        k: dict(
                            correct=v["dev"]["correct"],
                            n=v["dev"]["n"],
                            both=v["dev"]["both"],
                        )
                        for k, v in a["arms"].items()
                    },
                )
                for a in j["events"]
            ],
        )

    @classmethod
    def from_json(cls, path, **kw):
        return cls(_read(Path(path)), **kw)

    def inspect(self):
        return dict(
            schema=self.spec["schema"],
            fingerprint=self.fingerprint,
            settings=self.settings.copy(),
            protected=len(self.spec["protected"]),
            skills=[
                dict(
                    name=s["name"],
                    **{k: len(s[k]) for k in ("teach", "practice", "dev", "test")},
                )
                for s in self.spec["skills"]
            ],
        )

    def run(
        self,
        model,
        *,
        out,
        backend="auto",
        pause_after=None,
        preflight=False,
        progress=None,
        prior=None,
    ):
        cfg = self.settings
        if _key(self.spec) != self.fingerprint or _validate(self.spec) != cfg:
            raise ValueError("Task or settings changed")
        if pause_after is not None and (
            type(pause_after) is not int or pause_after < 1
        ):
            raise ValueError("Use a positive number of skills")
        root = Path(out)
        with _writer(root):
            start = time.monotonic()
            with _open(model, backend, cfg) as net:
                checks = _preflight(net, self.spec)
                path = root / "journal.json"
                folder = root / "branches"
                folder.mkdir(mode=0o700, exist_ok=True)
                binding = dict(
                    job=self.fingerprint,
                    base=net.profile,
                    backend=net.backend,
                    custom=sorted(self.verifiers),
                    schema="origami.run/1",
                )
                if self.versions:
                    binding["versions"] = self.versions
                previous = []
                if "review_budget" in cfg:
                    from .continual import capabilities

                    checks.update(capabilities(net, self, model))
                if root.is_symlink() or folder.is_symlink() or not folder.is_dir():
                    raise ValueError("Use a real private directory")
                if prior is not None and "review_budget" in cfg:
                    from .continual import inherit

                    previous = inherit(Path(prior), self, binding, folder, preflight)
                elif prior is not None:
                    from .job_io import read_bundle

                    parent = read_bundle(Path(prior))
                    if any(
                        parent["binding"][k] != binding[k] for k in ("base", "backend")
                    ):
                        raise ValueError("Different parent model or backend")
                    if any(s["name"] in parent["routes"] for s in self.spec["skills"]):
                        raise ValueError("Parent route would be shadowed")
                    binding["prior"] = _key(parent)
                    previous = parent["curves"]
                if "review_budget" in cfg:
                    from .continual import validate_replay

                    validate_replay(net, previous, checks)
                if preflight:
                    return dict(
                        status="checked",
                        backend=net.backend,
                        history=len(previous),
                        **checks,
                    )
                journal = dict(
                    binding=binding,
                    previous=previous,
                    events=[],
                    checks=checks,
                    elapsed=0,
                    work={},
                    phase="development",
                )
                if path.exists():
                    journal = _load(path)
                    if (
                        journal["binding"] != binding
                        or journal.get("previous", []) != previous
                    ):
                        raise ValueError("Changed job, model or backend")
                    if journal["phase"] == "done":
                        return self.verify(root)
                    if journal["phase"] == "auditing":
                        raise RuntimeError(
                            "Interrupted sealed audit. Do not reuse this panel."
                        )
                else:
                    if (root / "decision.json").exists():
                        raise ValueError("Missing journal")
                    _commit(path, journal)
                past = journal["elapsed"]
                spent = journal["work"].copy()

                def check(extra=0):
                    if past + time.monotonic() - start > cfg["seconds"]:
                        raise TimeoutError("Job time allowance exhausted")
                    if (
                        spent.get("updates", 0) + net.work["updates"] + extra
                        > cfg["max_updates"]
                    ):
                        raise TimeoutError("Job update allowance exhausted")

                def checkpoint():
                    journal["elapsed"] = past + time.monotonic() - start
                    journal["work"] = {
                        k: int(v) + spent.get(k, 0) for k, v in net.work.items()
                    }
                    _commit(path, journal)
                    if progress:
                        progress(
                            dict(
                                phase=journal["phase"],
                                skills=len(journal["events"]),
                                work=journal["work"].copy(),
                                elapsed=journal["elapsed"],
                            )
                        )

                base = net.fold.snapshot()
                events = journal["events"]
                skills = self.spec["skills"]
                for s in skills[len(events) :]:
                    try:
                        episode = _develop(
                            net,
                            base,
                            {
                                k: v
                                for k, v in s.items()
                                if k not in ("test", "incumbent")
                            },
                            previous + events,
                            cfg,
                            folder,
                            self.verifiers.get(s["name"]),
                            check,
                        )
                        check()
                    except Exception:
                        checkpoint()
                        raise
                    events.append(episode)
                    checkpoint()
                    if pause_after and len(events) >= pause_after:
                        return dict(status="paused", completed=len(events))
                check()
                journal["phase"] = "auditing"
                checkpoint()
                try:
                    result = _audit(
                        net,
                        base,
                        folder,
                        skills,
                        events,
                        self.spec["protected"],
                        cfg,
                        self.verifiers,
                        check,
                    )
                    check()
                except Exception:
                    checkpoint()
                    raise
                if _key(self.spec) != self.fingerprint or _validate(self.spec) != cfg:
                    raise ValueError("Task mutated during execution")
                result.update(
                    binding=binding,
                    history=_key(events),
                    status="accepted" if result["released"] else "blocked",
                )
                _commit(root / "decision.json", result)
                journal["phase"] = "done"
                checkpoint()
                return self.verify(root)

    def verify(self, out):
        path = Path(out)
        j = _load(path / "journal.json")
        d = _load(path / "decision.json")
        if "review_budget" in self.settings:
            from .continual import check_previous

            check_previous(path, j)
        if (
            j["phase"] != "done"
            or d["binding"] != j["binding"]
            or _key(j["events"]) != d["history"]
            or self.fingerprint != j["binding"]["job"]
            or _key(self.spec) != self.fingerprint
        ):
            raise ValueError("Mismatched job or history")
        for s, event, row in zip(
            self.spec["skills"], j["events"], d["skills"], strict=True
        ):
            if s["name"] != row["name"] or event["selected"] != row["selected"]:
                raise ValueError("Changed skill selection")
            for arm in row["arms"].values():
                if (
                    assess(s, s["test"], arm["outputs"], self.verifiers.get(s["name"]))
                    != arm
                ):
                    raise ValueError("Cannot reproduce task score")
            if row["accepted"] != (d["released"].get(s["name"]) == event["selected"]):
                raise ValueError("Unverified release")
        if (
            self.settings != _validate(self.spec)
            or j["binding"].get("versions", {}) != self.versions
        ):
            raise ValueError("Wrong verifier or settings")
        if len(j["events"]) != len(self.spec["skills"]) or len(d["skills"]) != len(
            j["events"]
        ):
            raise ValueError("Incomplete job")
        from .job_io import replay

        replay(self, path, j, d)
        return d

    @contextmanager
    def serve(self, model, out):
        root = Path(out)
        result = self.verify(root)
        events = _load(root / "journal.json")["events"]
        with _open(model, result["binding"]["backend"], self.settings) as net:
            if net.profile != result["binding"]["base"]:
                raise ValueError("Wrong base checkpoint")
            table = {s["name"]: (s, e) for s, e in zip(self.spec["skills"], events)}

            def serve_route(name, prompts):
                from .job_io import check_prompts

                check_prompts(prompts)
                if name is None:
                    return generate(net, prompts, original=True)
                if name not in result["released"] or name in self.disabled(out):
                    raise ValueError("Skill was not approved or is disabled")
                skill, event = table[name]
                _mount(net, root / "branches", event, event["selected"])
                return predict(
                    net, skill, [dict(prompt=q) for q in prompts], event["selected"]
                )

            yield serve_route

    @contextmanager
    def guarded(self, model, out, *, validate):
        """Use approved routes with a request-specific checker. Never executes actions."""
        from .continual import guard

        with self.serve(model, out) as serve:
            yield guard(serve, validate)

    def disabled(self, out):
        path = Path(out) / "routes.json"
        if not path.exists():
            return []
        rec = _load(path)
        if rec["job"] != self.fingerprint:
            raise ValueError("Wrong route manifest")
        disabled = set(rec["disabled"])
        for s in self.spec["skills"]:
            if disabled.intersection(s.get("depends", [])):
                disabled.add(s["name"])
        return sorted(disabled)

    def route(self, out, name, *, enabled):
        root = Path(out)
        with _writer(root):
            d = self.verify(root)
            if name not in d["released"] or type(enabled) is not bool:
                raise ValueError("Only approved skills can be routed")
            disabled = set(self.disabled(root))
            if enabled:
                deps = next(s for s in self.spec["skills"] if s["name"] == name).get(
                    "depends", []
                )
                if disabled.intersection(deps):
                    raise ValueError("Restore dependencies first")
                disabled.discard(name)
            else:
                disabled.add(name)
                for s in self.spec["skills"]:
                    if s["name"] in d["released"] and disabled.intersection(
                        s.get("depends", [])
                    ):
                        disabled.add(s["name"])
            _commit(
                root / "routes.json",
                dict(job=self.fingerprint, disabled=sorted(disabled)),
            )
            return sorted(disabled)
