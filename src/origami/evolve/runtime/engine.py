"""One native-model session for learning, qualification and serving."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..continual import capabilities, harm
from ..episodes import assess, delta, fit, generate, value, features
from ..job import (
    EvolveJob,
    _commit,
    _key,
    _open,
    _preflight,
    _validate,
    _writer,
)
from ..job_io import check_prompts
from .acquisition import acquire, synthesize, readout
from . import ledger, reporting
from .reporting import eligible
from .mastery import (
    RelationalMasteryGate,
    gate_reasons,
    choose_rehearsal,
    rehearsal_weights,
    replay_guard,
)

MODES = ("reset", "weights", "experience", "both", "foundation", "mastery")


def _grade(
    cfg, skill, original, candidate, dev, damage, protected_correct, *, legacy=False
):
    reasons = []
    if not eligible(dev, cfg, legacy):
        reasons.append("development floor")
    if not eligible(candidate, cfg, legacy):
        reasons.append("qualification floor")
    if (
        candidate["correct"] <= original["correct"]
        or candidate["both"] < original["both"]
    ):
        reasons.append("no retained gain")
    lost = sum(
        a and not b for a, b in zip(original["flags"], candidate["flags"], strict=True)
    )
    if lost > cfg["max_lost"]:
        reasons.append("regressed answers")
    if harm(skill, candidate) > cfg["max_harm"]:
        reasons.append("harm limit")
    if not protected_correct:
        reasons.append("no correct protected baseline")
    if cfg["max_forced_loss"] is not None and damage > cfg["max_forced_loss"]:
        reasons.append("forced interference")
    return reasons


def _trial(net, skill, checker):
    prompts = [row["prompt"] for row in skill["test"]]
    return assess(skill, skill["test"], generate(net, prompts), checker)


def _write_adapter(root, net, receipt):
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "candidate.safetensors"
        identifier = net.fold.identifier()
        net.fold.export(path, audit_digest=receipt)
        return ledger.store(root, path.read_bytes(), ".safetensors"), identifier


def _summary(key, e, cfg):
    return dict(
        **reporting.details(e, cfg),
        revision=key,
        skill=e["skill"],
        approved=e["approved"],
        reasons=e["reasons"],
        parent=e["parent"],
        method=e["method"],
        probe_pairs=len(e["acquisition"]["admitted"]) // 2,
        practice_pairs=e["training"]["rounds"][-1]["archive_pairs"],
        before=e["baseline"]["correct"],
        after=e["candidate"]["correct"],
        total=e["candidate"]["n"],
        complete_pairs=e["candidate"]["both"],
        mastery=e.get("mastery"),
        emphasis=e.get("emphasis"),
        forced_loss=e["forced_loss"],
        work=e["work"],
        seconds=e["seconds"],
    )


class LearningRuntime:
    """Local verified skill registry. Use one trusted directory per model and policy."""

    def __init__(
        self, model, *, directory, backend="auto", history="reset", mastery=None
    ):
        if history not in MODES or backend not in ("mlx", "hf", "auto"):
            raise ValueError("Invalid backend or learning history")
        if not str(model).strip():
            raise ValueError("Supply a local checkpoint")
        self.model = str(model)
        self.root = Path(directory)
        self.backend = backend
        self.history = history
        if mastery is not None and not isinstance(mastery, RelationalMasteryGate):
            raise ValueError("Supply a RelationalMasteryGate")
        if history in ("foundation", "mastery") and mastery is None:
            raise ValueError("A verified mastery course is required")
        self.mastery = mastery

    @classmethod
    def from_pretrained(
        cls, model, *, directory, backend="auto", history="reset", mastery=None
    ):
        """Bind a model lazily. No download, training or route change."""
        return cls(
            model,
            directory=directory,
            backend=backend,
            history=history,
            mastery=mastery,
        )

    def inspect(self, course):
        """Validate checkpoint layout, prompt lengths and budget before training."""
        self._validate(course)
        if self.mastery:
            self.mastery.validate(course, adaptive=self.history == "mastery")
        with _open(self.model, self.backend, course.settings) as net:
            net._runtime_single = True
            result = _preflight(net, course.spec)
            result.update(capabilities(net, course, self.model))
            result.pop("inheritance")
            return dict(
                result,
                history=self.history,
                mastery=self.mastery.contract() if self.mastery else None,
                backend=net.backend,
                base=net.profile,
            )

    @staticmethod
    def _validate(job):
        if (
            not isinstance(job, EvolveJob)
            or job.spec.get("schema") != "origami.job/2"
            or job.settings["mode"] != "adaptive"
        ):
            raise ValueError("Use compile_course or an adaptive continual job")
        if _key(job.spec) != job.fingerprint or _validate(job.spec) != job.settings:
            raise ValueError("Course changed after compilation")
        if set(job.versions) != set(job.verifiers) or any(
            not callable(v) for v in job.verifiers.values()
        ):
            raise ValueError("Pin all custom checker versions")
        if any(
            len(s["teach"]) > 256 or len(s["probe"]) > 1024 for s in job.spec["skills"]
        ):
            raise ValueError(
                "Use at most 256 teaching rows and 1024 probe rows per skill"
            )
        if any("incumbent" in skill for skill in job.spec["skills"]):
            raise ValueError("Incumbents come from this runtime")
        if "inheritance" in job.spec.get("settings", {}):
            raise ValueError(
                "Use the runtime history setting instead of job inheritance"
            )

    def learn(self, course, *, pause_after=None, progress=None):
        """Learn at skill boundaries. Repeating the same course resumes committed work."""
        self._validate(course)
        if pause_after is not None and (type(pause_after) != int or pause_after <= 0):
            raise ValueError("Use a positive number of skills")
        if self.mastery:
            self.mastery.validate(course, adaptive=self.history == "mastery")
        job = deepcopy(course.spec)
        cfg = course.settings.copy()
        started = perf_counter()
        with _writer(self.root), _open(self.model, self.backend, cfg) as net:
            net._runtime_single = True
            _preflight(net, job)
            capabilities(net, course, self.model)
            binding = dict(
                base=net.profile,
                serving=reporting.POLICY,
                backend=net.backend,
                history=self.history,
                settings=cfg,
                protected=_key(job["protected"]),
            )
            if self.mastery:
                binding["mastery"] = self.mastery.contract()
                binding["curriculum"] = _key([course.fingerprint, course.versions])
            file = self.root / "runtime.json"
            if file.exists() or file.is_symlink():
                state, entries = ledger.load(self.root)
                if "serving" not in state["binding"]:
                    raise ValueError(
                        "Legacy runs are read-only for training. Start a fresh directory for single-request qualification."
                    )
                if state["binding"] != binding:
                    raise ValueError(
                        "Use the original model, settings, protection and history"
                    )
            else:
                if any(p.name != "writer.lock" for p in self.root.iterdir()):
                    raise ValueError("Use an empty private directory")
                state = dict(
                    schema="origami.runtime/1", binding=binding, records=[], active={}
                )
                entries = {}
                _commit(file, state)
            run = _key([course.fingerprint, course.versions])
            prior = [e for e in entries.values() if e["run"] == run]
            if len(prior) == len(job["skills"]):
                return self.report()
            if prior and list(entries.values())[-len(prior) :] != prior:
                raise ValueError(
                    "Cannot splice an interrupted course into later history"
                )
            if self.mastery and state["active"] != {
                e["skill"]: key for key, e in entries.items() if e["approved"]
            }:
                raise ValueError("Restore the approved routes before resuming mastery")
            remaining = job["skills"][len(prior) :]
            if len(entries) + len(remaining) > 256:
                raise ValueError("Runtime history full")
            used = {v for e in entries.values() for v in e["seen"]}
            if any(used.intersection(ledger.identifiers(s)) for s in remaining):
                raise ValueError("Reused prompts or groups across courses")
            base = net.fold.snapshot()
            watch = [r["prompt"] for r in job["protected"]]
            before = generate(net, watch, original=True)
            correct = [
                x == r["answer"].strip() for x, r in zip(before, job["protected"])
            ]
            elapsed = sum(e["seconds"] + e["setup"]["seconds"] for e in prior)
            setup = dict(
                seconds=perf_counter() - started,
                work=dict(net.work),
                resume=bool(prior),
            )

            def check():
                if elapsed + perf_counter() - started > cfg["seconds"]:
                    raise TimeoutError("Course time limit")
                if (
                    net.work["updates"] + sum(e["work"]["updates"] for e in prior)
                    > cfg["max_updates"]
                ):
                    raise RuntimeError("Update budget exceeded")

            for i, skill in enumerate(remaining):
                check()
                net.fold.restore(base)
                event = self._step(
                    net,
                    base,
                    course,
                    skill,
                    state,
                    entries,
                    run,
                    watch,
                    before,
                    correct,
                    check,
                )
                check()
                self._validate(course)
                if run != _key([course.fingerprint, course.versions]):
                    raise ValueError("Verifier version changed")
                zero = {k: 0 for k in net.work}
                event["setup"] = (
                    setup if i == 0 else dict(seconds=0.0, work=zero, resume=False)
                )
                event["replay_seconds"] = 0.0
                event["replay_work"] = zero
                if self.mastery:
                    replay_started = perf_counter()
                    prior_work = dict(net.work)
                    event["replay"] = replay_guard(
                        self.root, net, state["active"], entries, course
                    )
                    event["replay_work"] = {
                        k: v - prior_work[k] for k, v in net.work.items()
                    }
                    event["replay_seconds"] = perf_counter() - replay_started
                    event["seconds"] += event["replay_seconds"]
                    check()
                ledger.append(self.root, state, event)
                key = state["records"][-1]
                entries[key] = event
                if progress:
                    progress(_summary(key, event, cfg))
                if pause_after == i + 1:
                    break
        return self.report()

    def _step(
        self,
        net,
        base,
        course,
        skill,
        state,
        entries,
        run,
        watch,
        before,
        correct,
        check,
    ):
        t = perf_counter()
        work = dict(net.work)
        cfg = state["binding"]["settings"]
        name = skill["name"]
        checker = course.verifiers.get(name)
        active = state["active"]
        missing = [k for k in skill.get("depends", []) if k not in active]
        dependencies = {k: active[k] for k in skill.get("depends", []) if k in active}
        # The teaching API has no handle to test rows.
        training = {k: v for k, v in skill.items() if k != "test"}
        history = (
            [e["acquisition"] for e in entries.values()]
            if self.history in ("both", "experience")
            else []
        )
        log = acquire(net, training, history, cfg, checker)
        del training["probe"]
        check()
        training["teach"] = training["teach"] + log["admitted"]
        parent = None
        if self.history in ("weights", "both", "mastery", "foundation"):
            parent = next(
                (
                    k
                    for k in (
                        list(entries)[:1]
                        if self.history == "foundation"
                        else reversed(entries)
                    )
                    if k in active.values() and entries[k]["method"] == "native"
                ),
                None,
            )
        if parent:
            ledger.mount(self.root, net, entries[parent])
        emphasis = (
            choose_rehearsal(list(entries.values()))
            if self.history == "mastery"
            else None
        )
        sampling = rehearsal_weights(training, emphasis)
        if sampling:
            sampling[len(skill["teach"]) // 2 :] = [1] * (len(log["admitted"]) // 2)
        result = fit(
            net,
            training,
            "recursive",
            cfg,
            skill["teach"][:2],
            checker,
            check,
            sampling=sampling,
        )
        check()
        # Derive a second candidate in the frozen representation space.
        # Train only on the reference pairs and verified probe admissions.
        reference = training["teach"][:256]
        head = synthesize(features(net, reference), [r["answer"] for r in reference])

        def score(rows):
            return assess(
                skill, rows, readout(net, head, [r["prompt"] for r in rows]), checker
            )

        read_dev = score(training["dev"])

        def rank(report):
            return eligible(report, cfg), value(report)

        method = "receiver" if rank(read_dev) > rank(result["dev"]) else "native"
        chosen = read_dev if method == "receiver" else result["dev"]
        # Lock one candidate before opening qualification rows.
        identifier = net.fold.identifier()
        best = net.fold.snapshot()
        receipt = _key([run, name, identifier, state["records"]])
        if checker and any(
            checker(r["prompt"], r["answer"]) is not True for r in skill["test"]
        ):
            raise ValueError("Checker rejects a qualification reference")
        prompts = [q["prompt"] for q in skill["test"]]
        native = _trial(net, skill, checker)
        candidate = score(skill["test"]) if method == "receiver" else native
        forced = (
            generate(net, watch) if method == "native" else readout(net, head, watch)
        )
        damage = sum(ok and a != b for ok, a, b in zip(correct, before, forced))
        net.fold.restore(base)
        baseline = _trial(net, skill, checker)
        if generate(net, watch, original=True) != before:
            raise RuntimeError("Original model changed")
        incumbent = None
        if name in active:
            incumbent = assess(
                skill,
                skill["test"],
                ledger.predict(self.root, net, entries[active[name]], prompts),
                checker,
            )
        reasons = _grade(cfg, skill, baseline, candidate, chosen, damage, sum(correct))
        if incumbent:
            for reason in _grade(
                cfg, skill, incumbent, candidate, chosen, damage, sum(correct)
            ):
                if reason not in reasons:
                    reasons.append("incumbent " + reason)
        if missing:
            reasons.append("disabled dependency")
        if any(name in entries[k]["depends"] for k in active.values()):
            reasons.append("active dependents")
        if method == "native" and result["effective_norm"] <= 0:
            reasons.append("empty update")
        mastery_report = None
        if self.mastery:
            mastery_report, blocked = gate_reasons(
                self.mastery, skill, candidate, missing
            )
            reasons.extend(blocked)
        adapter = None
        if not reasons:
            if method == "native":
                net.fold.restore(best)
                adapter, actual = _write_adapter(self.root, net, receipt)
                if actual != identifier:
                    raise ValueError("Snapshot mismatch")
            else:
                adapter = ledger.save_receiver(self.root, head)
            draft = dict(
                adapter=adapter, receipt=receipt, identifier=identifier, method=method
            )
            outputs = ledger.predict(self.root, net, draft, prompts)
            if assess(skill, skill["test"], outputs, checker) != candidate:
                raise ValueError("Cold artifact mismatch")
        net.fold.restore(base)
        return dict(
            binding=_key(state["binding"]),
            previous=list(entries)[-1:],
            run=run,
            skill=name,
            seen=ledger.identifiers(skill),
            depends=dependencies,
            parent=parent,
            verifier=course.versions.get(name, skill["verifier"]),
            qualification=dict(
                kind=skill["verifier"],
                protected_flags=correct,
                dependencies=skill.get("depends", []),
            ),
            acquisition=log,
            training=result,
            candidate=candidate,
            native=native,
            method=method,
            reader_dev=read_dev,
            mastery=mastery_report,
            emphasis=emphasis,
            baseline=baseline,
            incumbent=incumbent,
            protected=before,
            forced=forced,
            forced_loss=damage,
            reasons=reasons,
            approved=not reasons,
            adapter=adapter,
            identifier=identifier,
            receipt=receipt,
            seconds=perf_counter() - t,
            work=delta(net, work),
        )

    def readiness(self, required):
        """Check the application's full route contract without opening a model."""
        if not (self.root / "runtime.json").exists():
            return reporting.coverage({}, {}, required)
        state, entries = ledger.load(self.root)
        return reporting.coverage(state["active"], entries, required)

    def paired_results(self, course=None):
        """Private per-row transitions and outputs, including rejected attempts."""
        _, entries = ledger.load(self.root)
        if course is None:
            return list(reporting.paired(entries))
        self.verify(course)
        run = _key([course.fingerprint, course.versions])
        groups = {
            s["name"]: [r["group"] for r in s["test"]] for s in course.spec["skills"]
        }
        selected = {k: e for k, e in entries.items() if e["run"] == run}
        return [
            dict(row, group=groups[row["skill"]][row["row"] - 1])
            for row in reporting.paired(selected)
        ]

    def report(self, *, required=None):
        """Recheck artifact integrity and summarize committed attempts."""
        state, entries = ledger.load(self.root)
        return dict(
            active=state["active"],
            history=state["binding"]["history"],
            lessons=[
                _summary(k, v, state["binding"]["settings"]) for k, v in entries.items()
            ],
            qualification_shape=state["binding"].get("serving", "legacy batches"),
            serving_shape=reporting.POLICY,
            costs=reporting.costs(entries),
            readiness=(
                None
                if required is None
                else reporting.coverage(state["active"], entries, required)
            ),
            mastery=state["binding"].get("mastery"),
        )

    def verify(self, course):
        """Recompute verification, rehearsal and promotion decisions without model calls."""
        from .verification import verify

        self._validate(course)
        return verify(self.root, course)

    def recheck(self, course):
        """Remount active course revisions and compare the actual outputs to qualification.

        Disabled, superseded and rejected versions are never activated for this check.
        The returned map contains only the revisions actually replayed.
        """
        with self.serve() as ask:
            self.verify(course)
            state, entries = ledger.load(self.root)
            run = _key([course.fingerprint, course.versions])
            matched = {}
            for skill in course.spec["skills"]:
                name = skill["name"]
                key = state["active"].get(name)
                if key is None or entries[key]["run"] != run:
                    continue
                event = entries[key]
                answers = ask(name, [row["prompt"] for row in skill["test"]])
                if answers != event["candidate"]["outputs"]:
                    raise RuntimeError(f"Qualification answers changed for {name}")
                matched[name] = dict(
                    matched=len(answers),
                    correct=event["candidate"]["correct"],
                    method=event["method"],
                )
            return matched

    def audit_serving(self, course, *, bundle=None, sha256=None, required=None):
        """Compare singles, mixed, reversed and duplicate calls to saved answers."""
        from .inspection import audit

        return audit(self, course, bundle=bundle, sha256=sha256, required=required)

    def compare_foundation(self, course):
        """Measure the saved first native revision on each lesson after selection."""
        from .inspection import foundation

        return foundation(self, course)

    def evaluate_panel(self, course, panel):
        """Compare active, frozen and supplied baseline answers on independent prompts."""
        from .external import evaluate

        return evaluate(self, course, panel)

    def export(self, destination, *, required=None):
        """Export only active serving artifacts. Save the returned digest separately."""
        from .bundle import export

        return export(self.root, destination, required=required)

    @staticmethod
    def open_bundle(model, directory, *, sha256, required=None):
        """Open a digest-bound serving snapshot without exposing training records."""
        from .bundle import open_bundle

        return open_bundle(model, directory, sha256=sha256, required=required)

    def dashboard(self, path, *, required=None):
        """Write an offline aggregate HTML report to a new file."""
        from .dashboard import write

        return write(self.root, Path(path), required=required)

    def activate(self, skill, revision):
        """Atomically restore an approved revision. Pass None to disable a route."""
        with _writer(self.root):
            state, entries = ledger.load(self.root)
            if revision is None:
                if skill not in state["active"]:
                    raise ValueError("Inactive skill")
                del state["active"][skill]
            else:
                if not isinstance(revision, str):
                    raise ValueError("Supply a revision digest")
                state["active"][skill] = revision
            ledger.validate_routes(state, entries)
            _commit(self.root / "runtime.json", state)

    @contextmanager
    def serve(self, *, required=None):
        """Bind approved routes to one local model. No permission to execute actions."""
        with _writer(self.root):
            state, entries = ledger.load(self.root)
            reporting.enforce(state["active"], entries, required)
            binding = state["binding"]
            if self.backend not in ("auto", binding["backend"]):
                raise ValueError("Wrong backend")
            with _open(self.model, binding["backend"], binding["settings"]) as net:
                net._runtime_single = True
                if net.profile != binding["base"]:
                    raise ValueError("Wrong base model")

                opened = True

                def ask(skill, prompts):
                    if not opened:
                        raise RuntimeError("Serving session closed")
                    check_prompts(prompts)
                    if skill is None:
                        return generate(net, prompts, original=True)
                    if skill not in state["active"]:
                        raise ValueError("No approved active skill")
                    return ledger.predict(
                        self.root, net, entries[state["active"][skill]], prompts
                    )

                try:
                    yield ask
                finally:
                    opened = False

    def review(self, course, skill, prompt, *, verify, authorize):
        """Verify an active answer and permit at most one sandbox retry.

        verify(prompt, answer) must be independent. Only literal True releases
        text. Supply a trusted authorize(stage, name) for the request and all
        evidence access. This read-only path never appends a teaching example.
        """
        from .acquisition import investigate

        if authorize("request", None) is not True:
            raise PermissionError("Request denied")
        self._validate(course)
        check_prompts([prompt])
        with _writer(self.root):
            state, entries = ledger.load(self.root)
            cfg = state["binding"]
            if self.backend not in ("auto", cfg["backend"]):
                raise ValueError("Wrong backend")
            if skill not in state["active"]:
                raise ValueError("Inactive skill")
            event = entries[state["active"][skill]]
            if event["run"] != _key([course.fingerprint, course.versions]):
                raise ValueError("Supply the original course for this skill")
            data = next(s for s in course.spec["skills"] if s["name"] == skill)
            teaching = dict(teach=data["teach"])
            history = (
                [v["acquisition"] for v in entries.values()]
                if cfg["history"] in ("both", "experience")
                else []
            )
            with _open(self.model, cfg["backend"], cfg["settings"]) as net:
                net._runtime_single = True
                if net.profile != cfg["base"]:
                    raise ValueError("Wrong base model")
                original = ledger.predict(self.root, net, event, [prompt])[0]
                result = investigate(
                    net,
                    teaching,
                    prompt,
                    history,
                    original,
                    verify=verify,
                    authorize=authorize,
                )
                return dict(result, work=dict(net.work))
