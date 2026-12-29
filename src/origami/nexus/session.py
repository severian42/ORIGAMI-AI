"""Append-only private learning sessions and small, pinned decision exports."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib, json, os, tempfile
from pathlib import Path
import numpy as np
from .experience import clean, key, compile_experience, digest, feature, prepare
from .model import identify, observe, Limits
from .learning import Budget, transition
from .isolation import Isolation
from .exposure import Exposure, exclusive, identities


def _write(path, record):
    """Install once without clobbering a concurrent writer."""
    path = Path(path)
    data = json.dumps(
        record, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    if len(data) > 32 * 2**20:
        raise ValueError("Revision exceeds 32 MiB")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def _pinned(path, pin):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 2**20:
        raise ValueError("Invalid artifact path")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("Revision digest mismatch")
    return json.loads(data)


@dataclass(frozen=True)
class Decision:
    answer: str | None
    action: str
    margin: float | None
    changed: bool
    beats_other_tokens: bool | None


def _predict(values, w, threshold, isolation=None):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Choose a nonnegative margin")
    x, s, a = feature(values)
    motion = 0.0 if w is None else float(x @ w)
    if isolation is not None:
        motion *= float(isolation.strength(x))
    shift = motion / 2
    z = s + np.array([-shift, shift])
    diff = float(s[1] - s[0]) + motion
    if not np.isfinite(diff):
        raise ValueError("Nonfinite decision margin")
    accept = abs(diff) > threshold
    return Decision(
        ("yes" if diff > 0 else "no") if accept else None,
        (
            ("preserve" if w is None else "isolate" if isolation else "receiver")
            if accept
            else "abstain"
        ),
        diff,
        bool(np.sign(s[1] - s[0]) != (np.sign(diff) if accept else 0)),
        bool(z.max() > a),
    )


class Nexus:
    """Private binary decision loop. Checkpoint explicitly to create a restart pin."""

    def __init__(self, read, *, identity, verify, version, budget=Budget()):
        if not callable(read) or not callable(verify) or not isinstance(budget, Budget):
            raise TypeError("Supply a reader, verifier and Budget")
        self.read = read
        self.verify = verify
        self.identity = clean(identity)
        self.version = clean(version)
        self.budget = budget
        self._past = []
        self._events = []
        self._exposure = Exposure()
        self._memory = {}
        self._weights = None
        self._history = []
        self._frozen = False
        self._isolation = None
        self._anchors = []
        self._alternate_deltas = None
        self._prior_isolation = None
        self._reviewing = False
        self._audit = None

    def _expose(self, operation, keys):
        revision = self._events[-1]["id"] if self._events else None
        self._exposure.record(operation, revision, keys)

    @classmethod
    @contextmanager
    def local(
        cls,
        model,
        *,
        verify,
        version,
        backend="auto",
        limits=Limits(),
        budget=Budget(),
        folder=".",
        labels=(" no", " yes"),
    ):
        """Bind a local frozen model. Use a single worker for the lifetime of this context."""
        with observe(
            model, backend=backend, limits=limits, folder=folder, labels=labels
        ) as reader:
            identity = digest(
                ["nexus-11.0", identify(model), reader.backend, reader.labels]
            )
            yield cls(
                reader, identity=identity, verify=verify, version=version, budget=budget
            )

    @staticmethod
    def text(model, *, directory, backend="auto"):
        """Open the existing generative Evolve workflow on a supported base."""
        from ..integrated import Model

        cfg = json.loads((Path(model) / "config.json").read_text())
        if cfg.get("model_type") == "inkling2_loop":
            raise ValueError(
                "Only frozen short text decisions are supported for Inkling"
            )
        return Model.load(model, directory=directory, backend=backend)

    @staticmethod
    def compile(rows, **kwargs):
        return compile_experience(rows, **kwargs)

    @property
    def weights(self):
        return None if self._weights is None else self._weights.copy()

    @property
    def history(self):
        return json.loads(json.dumps([e["receipt"] for e in self._events]))

    def decide(self, prompt, *, min_margin=0.0, memory=False):
        """Optional exact checked recall. By default no memory or task ID is used."""
        clean(prompt)
        if memory and prompt in self._memory:
            return Decision(self._memory[prompt], "memory", None, False, None)
        return _predict(self.read(prompt), self._weights, min_margin, self._isolation)

    @exclusive
    def isolate(self, evidence):
        """Fit one terminal repair using explicit repair pairs plus all earlier gates.

        A successful receipt still requires fresh qualification before export.
        On abstention the current revision is unchanged. Undo before further learning.
        """
        from .calibration import calibrate

        return calibrate(self, evidence)

    @exclusive
    def discover(self, pool, *, review, limit=None):
        """Buy verified judgments on unlabeled prompts to refine an isolated receiver.

        Pass an iterable of fresh strings and review(prompt) returning yes, no
        or None. The session independently verifies each returned answer. One
        terminal pass per isolation revision. Qualify separately before export.
        """
        from .discovery import discover

        return discover(self, pool, review=review, limit=limit)

    @exclusive
    def discover_views(self, groups, *, review, limit=None):
        """Select and verify whole incidents presented in two to four forms.

        Each tuple must refer to one source of truth. Return yes, no or None
        from review(tuple_of_prompts). Supply fresh view groups to qualify.
        """
        from .view_session import discover_views

        return discover_views(self, groups, review=review, limit=limit)

    def explain(self, prompt):
        """Read once. Show the binary margins and the strength needed to switch sign."""
        clean(prompt)
        if self._weights is None:
            raise ValueError("Learn a receiver first")
        values = self.read(prompt)
        report = (self._isolation or Isolation("scalar", 1.0)).explain(
            values, self._weights
        )
        if self._alternate_deltas is not None:
            from .discovery import reach

            x, _, _ = feature(values)
            report["review_range"] = reach(
                x,
                report["base"],
                float(x @ self._weights),
                self._isolation,
                self._alternate_deltas,
            )
        return report

    def plan(self, experience, *, adapt=None):
        """Bound reads and fit work without querying either model or verifier."""
        from .bridge import estimate

        if (
            self._frozen
            or self._isolation is not None
            or len(self._events) >= self.budget.max_lessons
        ):
            raise ValueError("Learning disabled or budget exhausted")
        return estimate(experience, budget=self.budget, adapt=adapt)

    @exclusive
    def check_format(self, pilot, *, formats, generate, min_pairs):
        """Compare frozen generations on disjoint pilot groups before paying for training."""
        from .bridge import check_format

        return check_format(
            self, pilot, formats=formats, generate=generate, min_pairs=min_pairs
        )

    @exclusive
    def course(self, model, *, test, settings=None, rounds=None, render=None):
        """Hand evidence to generative Evolve. Fresh evaluation is mandatory."""
        if self._isolation is not None:
            raise ValueError("Undo isolation before transferring a course")
        from .bridge import generative_course

        return generative_course(
            self, model, test=test, settings=settings, rounds=rounds, render=render
        )

    @exclusive
    def investigate(self, events, *, contrast):
        """Ask the application for truth on two variants of each unlabeled event.

        The callback constructs the two inputs. Both labels must be decisive.
        The application is queried again at admission to catch unstable verdicts.
        """
        from .experience import bounded

        if not callable(contrast):
            raise TypeError("Provide a contrast constructor")
        if (
            self._frozen
            or self._isolation is not None
            or len(self._events) >= self.budget.max_lessons
        ):
            raise ValueError("Learning disabled or budget exhausted")
        rows = []
        for event in bounded(events, min(128, self.budget.reads // 2)):
            prompts = bounded(contrast(event), 2)
            if len(prompts) != 2:
                raise ValueError("Construct exactly two prompts")
            group = clean(event["group"])
            self._expose("investigate", {key(group), *(key(p) for p in prompts)})
            cases = []
            for prompt in prompts:
                clean(prompt)
                yes, no = self.verify(prompt, "yes"), self.verify(prompt, "no")
                if type(yes) != bool or type(no) != bool or yes == no:
                    return dict(decision="abstain", reason="unresolved", reads=0)
                cases.append(dict(prompt=prompt, answer="yes" if yes else "no"))
            if cases[0]["answer"] == cases[1]["answer"]:
                return dict(decision="abstain", reason="unchanged_consequence", reads=0)
            rows.append(
                dict(
                    skill=event["skill"],
                    group=group,
                    role=event.get("role"),
                    cases=cases,
                )
            )
        return self._learn(compile_experience(rows), investigated=True)

    @exclusive
    def learn(self, experience, *, adapt=None):
        """Compile one lesson, protect a panel or defer it to exact recall."""
        if self._isolation is not None:
            raise ValueError("Undo isolation before learning")
        if self._frozen:
            raise ValueError("Serving-only receiver")
        if len(self._events) >= self.budget.max_lessons:
            raise ValueError("Lesson limit reached")
        return self._learn(compile_experience(experience, adapt=adapt))

    def _learn(self, rows, *, investigated=False):
        if sum(g["role"] == "teach" for g in rows) > 128:
            raise ValueError("At most 128 teaching groups")
        ids = identities(rows)
        if not investigated and not self._exposure.keys.isdisjoint(ids):
            raise ValueError("Evidence reused across lessons")
        roles = {g["role"] for g in rows}
        if len({g["skill"] for g in rows}) != 1:
            raise ValueError("One skill per lesson")
        if "protect" in roles and len(roles) > 1:
            raise ValueError("Register protection separately")
        protect = roles == {"protect"}
        enough = 2 * len(rows) <= self.budget.reads
        learnable = {"teach", "check", "dev"} <= roles and self.budget.rounds and enough
        if protect and (not enough or self._weights is not None):
            raise ValueError("Register affordable protection before learning")
        if not protect and not learnable and roles - {"teach", "practice"}:
            return dict(
                decision="abstain", reason="missing_evidence_or_budget", reads=0
            )
        if not protect and not learnable and len(rows) > 128:
            raise ValueError("Recall capacity exceeded")
        if not investigated:
            self._expose("lesson", ids)
        if not protect and not learnable:
            from .experience import authorize

            authorize(rows, self.verify)
            pairs = []
            w = self._weights
            detail = dict(decision="store", reason="exact_only", rounds=[])
        else:
            pairs = prepare(rows, self.read, self.verify)
            dim = pairs[0].x.shape[1]
            if any(p.x.shape != (2, dim) for p in self._past + pairs):
                raise ValueError("Changed representation width")
            if protect:
                w = None
                detail = dict(decision="protect", reason="initial_panel", rounds=[])
            else:
                parent = np.zeros(dim) if self._weights is None else self._weights
                w, detail = transition(parent, self._past, pairs, budget=self.budget)
                if detail["decision"] != "consolidate":
                    w = self._weights
        allowed = {k for trial in detail["rounds"] for k in trial["practice"]}
        keep = [p for p in pairs if p.role != "practice" or p.group in allowed]
        receipt = dict(
            **detail,
            reads=2 * len(pairs),
            skill=rows[0]["skill"],
            source=digest(rows),
            parent=self._events[-1]["id"] if self._events else None,
            weights=digest(w.tolist() if w is not None else None),
        )
        event = dict(rows=rows, receipt=receipt, id=digest(receipt))
        self._audit = None
        self._history.append((self._weights, len(self._past)))
        self._past.extend(keep)
        self._events.append(event)
        self._weights = w
        if detail["decision"] == "store":
            self._memory.update(
                {c["prompt"]: c["answer"] for g in rows for c in g["cases"]}
            )
        return json.loads(json.dumps(receipt))

    @exclusive
    def undo(self):
        """Roll back the model event. Its evidence remains permanently ineligible."""
        if not self._events:
            raise ValueError("No earlier revision")
        self._audit = None
        self._weights, count = self._history.pop()
        del self._past[count:]
        event = self._events.pop()
        if event["receipt"]["decision"] in ("discover", "discover_views"):
            self._isolation = self._prior_isolation
            self._prior_isolation = None
            self._alternate_deltas = None
        if event["receipt"]["decision"] == "isolate":
            self._anchors = []
            self._isolation = None
        for g in event["rows"]:
            for c in g["cases"]:
                self._memory.pop(c["prompt"], None)

    @exclusive
    def qualify(self, test):
        """Check the current receiver on disjoint application tests before export."""
        from .qualification import qualify

        self._audit = qualify(self, test)
        return json.loads(json.dumps(self._audit))

    @exclusive
    def save(self, path, *, serving=False):
        """Save either private replay evidence or a prompt-free approved decision vector."""
        data = dict(
            format=(
                "nexus-11.3"
                if self._events
                and self._events[-1]["receipt"]["decision"] == "discover_views"
                else (
                    "nexus-11.2"
                    if self._prior_isolation
                    else "nexus-11.1" if self._isolation else "nexus-11"
                )
            ),
            identity=self.identity,
            version=self.version,
        )
        if serving:
            if self._weights is None or self._frozen:
                raise ValueError("No verified change to export")
            if (
                not self._audit
                or not self._audit["passed"]
                or self._audit["revision"] != self._events[-1]["id"]
                or self._events[-1]["receipt"]["weights"]
                != digest(self._weights.tolist())
            ):
                raise ValueError(
                    "Serving requires independent qualification of this revision"
                )
            if self._isolation:
                data["isolation"] = asdict(self._isolation)
                if digest(data["isolation"]) != self._events[-1]["receipt"]["policy"]:
                    raise ValueError("Isolation changed since qualification")
            data.update(
                qualification=digest(self._audit),
                kind="receiver",
                weights=self._weights.tolist(),
                revision=self._events[-1]["id"],
            )
        else:
            if not self._exposure.keys:
                raise ValueError("No private history")
            live = set()
            for event in self._events:
                live.update(identities(event["rows"]))
                live.update(key(p) for p in event.get("pool", ()))
            data.update(
                kind="journal",
                budget=asdict(self.budget),
                events=self._events,
                reserved=sorted(self._exposure.keys - live),
                exposure=self._exposure.export(),
            )
        return _write(path, data)

    @exclusive
    def restore(self, path, *, sha256):
        """Restore into a new session. Private journal replay checks every decision."""
        if self._events or self._frozen or self._exposure.keys:
            raise ValueError("Restore requires a new session")
        data = _pinned(path, sha256)
        views = data["format"] == "nexus-11.3"
        active = views or data["format"] == "nexus-11.2"
        isolated = active or data["format"] == "nexus-11.1"
        if (not isolated and data["format"] != "nexus-11") or (
            data["identity"],
            data["version"],
        ) != (self.identity, self.version):
            raise ValueError("Wrong model or verifier")
        if data["kind"] == "receiver":
            if (
                not isinstance(data.get("qualification"), str)
                or len(data["qualification"]) != 64
            ):
                raise ValueError("Unqualified receiver")
            w = np.asarray(data["weights"], dtype=float)
            if (
                w.ndim != 1
                or not 1 <= w.size <= 65536
                or not np.linalg.norm(w) <= 60.000001
            ):
                raise ValueError("Invalid receiver")
            if isolated != ("isolation" in data):
                raise ValueError("Inconsistent receiver format")
            if isolated:
                policy = Isolation(**data["isolation"])
                if policy.method == "preserve" or (
                    policy.direction and len(policy.direction) != w.size
                ):
                    raise ValueError("Incompatible isolation")
                self._isolation = policy
            self._weights = w
            self._frozen = True
        elif data["kind"] == "journal" and asdict(self.budget) == {
            "discovery_reviews": 8,
            **data["budget"],
        }:
            staged = Nexus(
                self.read,
                identity=self.identity,
                verify=self.verify,
                version=self.version,
                budget=self.budget,
            )
            for event in data["events"]:
                action = event["receipt"]["decision"]
                if action == "discover_views":
                    from .view_session import replay_views

                    replay = replay_views(staged, event)
                elif action == "discover":
                    from .discovery import replay as replay_discovery

                    replay = replay_discovery(staged, event)
                elif action == "isolate":
                    replay = staged.isolate(event["rows"])
                else:
                    replay = staged.learn(event["rows"])
                if replay != event["receipt"] or digest(replay) != event["id"]:
                    raise ValueError("Replay differs")
            if views != bool(
                staged._events
                and staged._events[-1]["receipt"]["decision"] == "discover_views"
            ):
                raise ValueError("Inconsistent discovery format")
            if isolated != (staged._isolation is not None) or active != (
                staged._prior_isolation is not None
            ):
                raise ValueError("Inconsistent journal format")
            staged._exposure = Exposure.restore(data, staged._exposure)
            self.__dict__.update(staged.__dict__)
        else:
            raise ValueError("Unknown format or changed budget")
        return self
