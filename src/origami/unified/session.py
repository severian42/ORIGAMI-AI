"""One local entry point for lessons, frozen checks and verified serving."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..evolve.job import EvolveJob, _key
from ..evolve.runtime import LearningRuntime, compile_course
from ..evolve.runtime.reporting import names


@dataclass(frozen=True)
class Verify:
    """A built-in comparison, optionally backed by a versioned application check."""

    kind: str = "exact"
    check: Callable | None = None
    version: str | None = None

    def __post_init__(self):
        if self.kind not in ("exact", "number", "json", "pickup", "program"):
            raise ValueError("Unknown verification kind")
        if self.check is None:
            if self.version is not None:
                raise ValueError("Only callbacks need a version")
        elif (
            not callable(self.check)
            or not isinstance(self.version, str)
            or not self.version.strip()
        ):
            raise ValueError("Provide a callable and a nonempty verifier version")

    @staticmethod
    def artifacts(rows, *, check):
        """Check old and new outputs, including non-text artifacts, by capability."""
        from .evidence import artifacts

        return artifacts(rows, check=check)

    def accepts(self, prompt, expected, actual):
        from ..evolve.verification import equivalent

        if not isinstance(actual, str) or not actual.strip():
            return False
        if self.check is None:
            return equivalent(self.kind, expected, actual)
        value = self.check(prompt, actual)
        if type(value) is not bool:
            raise ValueError("Verifier must return a bool")
        return value


def _records(experience):
    if isinstance(experience, (str, bytes, dict)):
        raise TypeError("Supply an iterable of grouped records")
    for i, record in enumerate(experience):
        if i >= 65536:
            raise ValueError("Too many groups in a course")
        if not isinstance(record, dict) or "skill" not in record:
            raise ValueError("Each record needs a skill")
        yield record


class SkillMemory:
    """Versioned skills, separate from document memory. Only approved revisions can be restored."""

    def __init__(self, runtime):
        self.runtime = runtime

    @property
    def active(self):
        if not (self.runtime.root / "runtime.json").exists():
            return {}
        return self.runtime.report()["active"]

    def history(self, skill):
        return [v for v in self.runtime.report()["lessons"] if v["skill"] == skill]

    def restore(self, skill, revision):
        if not isinstance(revision, str) or not revision:
            raise ValueError("Specify a revision")
        self.runtime.activate(skill, revision)

    def disable(self, skill):
        self.runtime.activate(skill, None)


class Workbench:
    """Portable aggregate review. Raw prompts remain in the private ledger."""

    def __init__(self, runtime, course=None):
        self.runtime = runtime
        self.course = course

    def write(self, path, *, required=None):
        if self.course is None:
            return self.runtime.dashboard(path, required=required)
        from ..evolve.runtime import dashboard

        if required is None:
            required = [s["name"] for s in self.course.spec["skills"]]
        self.runtime.verify(self.course)
        return dashboard.write(
            self.runtime.root, path, required=required, course=self.course
        )


class Run:
    """The outcome of one course. A completed run can still have no approved skills."""

    def __init__(self, runtime, course):
        self.runtime = runtime
        self.course = course
        self.required = tuple(r["name"] for r in course.spec["skills"])
        self.workbench = Workbench(runtime, course)
        self.memory = SkillMemory(runtime)
        self._binding = _key([course.fingerprint, course.versions])
        self._active = self.memory.active.copy()

    def report(self):
        from ..evolve.runtime import ledger, reporting

        self.runtime._validate(self.course)
        result = self.runtime.report(required=self.required)
        _, entries = ledger.load(self.runtime.root)
        for attempt in result["lessons"]:
            event = entries[attempt["revision"]]
            if event["run"] == self._binding:
                attempt["protection"] = reporting.protection(
                    event, self.course.spec["protected"]
                )
        return result

    def consolidate(
        self,
        teach,
        development,
        *,
        audit,
        protected,
        parent=None,
        replay_pairs=0,
        initialization="inherit",
        policy="relational",
        epochs=3,
        lr=0.0003,
        seed=811,
        seconds=1800,
        max_updates=128,
        min_pairs=0.5,
        checkers=None,
        version=None,
        observe=None,
        transfer=None,
        windows=None,
    ):
        """Build a single native successor for all active skills and any new tasks."""
        from .shared import consolidate

        return consolidate(
            self,
            teach,
            development,
            audit=audit,
            protected=protected,
            parent=parent,
            replay_pairs=replay_pairs,
            initialization=initialization,
            policy=policy,
            epochs=epochs,
            lr=lr,
            seed=seed,
            seconds=seconds,
            max_updates=max_updates,
            min_pairs=min_pairs,
            checkers=checkers,
            version=version,
            observe=observe,
            transfer=transfer,
            windows=windows,
        )

    def remember(
        self,
        teach,
        development,
        *,
        parent,
        audit,
        protected,
        transfer,
        observe=None,
        replay_pairs=0,
        seconds=1800,
        min_pairs=0.5,
        checkers=None,
        version=None,
    ):
        """Test a new fast memory on the shared parent without any optimizer steps."""
        from .homeostasis import Homeostasis

        return self.homeostasis(
            teach,
            development,
            parent=parent,
            audit=audit,
            protected=protected,
            transfer=transfer,
            observe=observe,
            replay_pairs=replay_pairs,
            seconds=seconds,
            min_pairs=min_pairs,
            checkers=checkers,
            version=version,
            config=Homeostasis(mode="engram"),
            strategy="memory",
            epochs=1,
        )

    def homeostasis(
        self,
        teach,
        development,
        *,
        parent,
        audit,
        protected,
        transfer,
        config=None,
        strategy="consolidate",
        windows=None,
        observe=None,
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
        """Consolidate against a verified shared adapter with a separate transfer veto."""
        from .homeostasis import Homeostasis
        from .shared import consolidate

        if transfer is None:
            raise ValueError("Require an independent transfer panel")
        return consolidate(
            self,
            teach,
            development,
            parent=parent,
            audit=audit,
            protected=protected,
            transfer=transfer,
            homeostasis=Homeostasis() if config is None else config,
            strategy=strategy,
            windows=windows,
            observe=observe,
            replay_pairs=replay_pairs,
            epochs=epochs,
            lr=lr,
            seed=seed,
            seconds=seconds,
            max_updates=max_updates,
            min_pairs=min_pairs,
            checkers=checkers,
            version=version,
        )

    def review(self, skill, prompt, *, verify, authorize):
        """Check an answer and allow one authorized, read-only investigation."""
        return self.runtime.review(
            self.course, skill, prompt, verify=verify, authorize=authorize
        )

    def evaluate(self, panel):
        """Compare approved skills with frozen behavior on independent application cases."""
        return self.runtime.evaluate_panel(self.course, panel)

    def verify(self, *, replay=False):
        return (
            self.runtime.recheck(self.course)
            if replay
            else self.runtime.verify(self.course)
        )

    def serve(self, *, required=None):
        return self.runtime.serve(
            required=self.required if required is None else required
        )

    def save_verified(self, destination, *, required=None):
        """Export only the exact active set that passed this course and live replay."""
        if _key([self.course.fingerprint, self.course.versions]) != self._binding:
            raise ValueError("Course changed")
        requested = self.required if required is None else tuple(names(required))
        if (
            not set(requested) <= set(self._active) <= set(self.required)
            or self.memory.active != self._active
        ):
            raise ValueError(
                "Need unchanged, approved revisions for all requested skills from this course"
            )
        if set(self.verify(replay=True)) != set(self._active):
            raise ValueError("Incomplete live replay")
        from ..evolve.runtime.bundle import export

        return export(
            self.runtime.root,
            destination,
            required=requested,
            expected=self._active,
            subset=True,
        )


class LocalModel:
    """A lazy local checkpoint binding. Training requires evolve() or explicit consolidation."""

    def __init__(self, model, *, directory="origami-run", backend="auto"):
        if not str(model).strip() or not str(directory).strip():
            raise ValueError("Missing local paths")
        self.path = Path(model).expanduser().resolve(strict=True)
        if not self.path.is_dir():
            raise ValueError("Use a local model directory")
        folder = Path(directory).expanduser()
        if folder.is_symlink():
            raise ValueError("Use a private run directory, not a symlink")
        self.directory = folder.resolve()
        if self.directory == self.path or self.path in self.directory.parents:
            raise ValueError("Keep runs outside model folders")
        self.backend = backend
        self._protection = {}
        self.memory = SkillMemory(self._runtime())
        self.workbench = Workbench(self._runtime())

    def _runtime(self, strategy="reset", mastery=None):
        return LearningRuntime(
            self.path,
            directory=self.directory,
            backend=self.backend,
            history=("reset" if strategy == "auto" else strategy),
            mastery=mastery,
        )

    @staticmethod
    def workshop(*, weight_gb=10):
        """Return a complete synthetic print-shop course and independent application panel."""
        from ..evolve.runtime.workshop import workshop

        course, panel = workshop()
        course.spec["settings"]["weight_gb"] = weight_gb
        return EvolveJob(course.spec), panel

    def open_run(self, experience, **options):
        """Reconstruct a completed course from local decisions. No training or model load."""
        course = self.course(experience, **options)
        runtime = self._runtime()
        runtime.verify(course)
        return Run(runtime, course)

    def protect(self, **skills):
        """Register named, trusted prompt/answer pairs for forced and bypass checks."""
        if not skills:
            raise ValueError("Name at least one protected skill")
        pending = {}
        for name, items in skills.items():
            names([name])
            if name in self._protection:
                raise ValueError("Duplicate protection name")
            rows = []
            for i, item in enumerate(items):
                if (
                    i >= 8192
                    or not isinstance(item, dict)
                    or set(item) != {"prompt", "answer"}
                    or not all(isinstance(v, str) and v.strip() for v in item.values())
                ):
                    raise ValueError("Use bounded prompt/answer records")
                rows.append(dict(item))
            if (
                not rows
                or len(rows) % 2
                or any(
                    rows[j]["answer"].strip() == rows[j + 1]["answer"].strip()
                    for j in range(0, len(rows), 2)
                )
            ):
                raise ValueError("Protect with complete pairs of distinct answers")
            pending[name] = rows
        self._protection.update(pending)
        return self

    def course(self, experience, *, verifier="exact", settings=None, rounds=None):
        """Compile scenario groups. Split assignment and authority stay with the caller."""
        if isinstance(experience, EvolveJob):
            if (
                (
                    self._protection
                    and experience.spec.get("protected")
                    != [
                        dict(v, group=f"protect-{k}-{j//2}")
                        for k, items in self._protection.items()
                        for j, v in enumerate(items)
                    ]
                )
                or settings is not None
                or rounds is not None
                or verifier != "exact"
            ):
                raise ValueError(
                    "A compiled course already owns protection, settings and verification"
                )
            return experience
        rows = list(_records(experience))
        if self._protection and any(r.get("role") == "protected" for r in rows):
            raise ValueError("Declare protection once")
        for name, cases in self._protection.items():
            rows.extend(
                dict(
                    skill=None,
                    role="protected",
                    group=f"protect-{name}-{i//2}",
                    cases=cases[i : i + 2],
                )
                for i in range(0, len(cases), 2)
            )
        keys = list(dict.fromkeys(r["skill"] for r in rows if r["skill"] is not None))
        names(keys)
        rules = verifier if isinstance(verifier, dict) else {k: verifier for k in keys}
        if set(rules) != set(keys):
            raise ValueError("Provide exactly one verifier per skill")
        rules = {k: v if isinstance(v, Verify) else Verify(v) for k, v in rules.items()}
        cfg = dict(settings or {})
        if rounds is not None:
            if "rounds" in cfg:
                raise ValueError("Declare rounds once")
            cfg["rounds"] = rounds
        if not any(r.get("role") == "probe" for r in rows):
            cfg.setdefault("review_budget", 0)
        return compile_course(
            rows,
            kinds={k: v.kind for k, v in rules.items()},
            settings=cfg,
            verifiers={k: v.check for k, v in rules.items() if v.check is not None},
            verifier_versions={
                k: v.version for k, v in rules.items() if v.check is not None
            },
        )

    def inspect(self, experience, *, strategy="auto", mastery=None, **options):
        return self._runtime(strategy, mastery).inspect(
            self.course(experience, **options)
        )

    def evolve(
        self,
        experience,
        *,
        strategy="auto",
        mastery=None,
        progress=None,
        pause_after=None,
        **options,
    ):
        """Auto selects a native adapter or frozen reader per skill on development data."""
        course = self.course(experience, **options)
        runtime = self._runtime(strategy, mastery)
        runtime.learn(course, progress=progress, pause_after=pause_after)
        return Run(runtime, course)

    def serve(self, *, required=None):
        return self._runtime().serve(required=required)

    def open_engram(self, path, *, sha256, parent):
        """Serve a verified memory separately from a consolidated model."""
        from .sequence_memory import open_engram

        return open_engram(self, path, sha256=sha256, parent=parent)

    def open_shared(self, directory, *, sha256):
        """Open a qualified shared adapter. Every prompt uses identical weights."""
        from .shared import open_shared

        return open_shared(self, directory, sha256=sha256)

    def open_verified(self, directory, *, sha256, required=None):
        """Validate an exported bundle against a separately stored digest and this base."""
        return LearningRuntime.open_bundle(
            self.path, directory, sha256=sha256, required=required
        )

    def diagnose(self, *, reference, tasks, **options):
        from .diagnosis import diagnose

        return diagnose(self, reference, tasks, **options)

    def repair(self, report, **options):
        from .diagnosis import repair

        return repair(self, report, **options)

    def measure(self, prompts, *, skill=None, weight_gb=10):
        """Capture pre-final-block states. Pass an approved native skill to measure its effect."""
        from .geometry import measure

        return measure(self, prompts, skill=skill, weight_gb=weight_gb)

    def open_repair(self, path, *, sha256):
        """Mount an admitted readout repair for the life of a context manager."""
        from .diagnosis import open_repair

        return open_repair(self, path, sha256=sha256)
