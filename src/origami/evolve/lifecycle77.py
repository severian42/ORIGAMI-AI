"""Verified event histories, learned amendment proposals and restorable receiver versions."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json
import numpy as np

from .artifacts import write_once
from .job import _key
from .temporal76 import (
    TemporalReceiver,
    TemporalBranches,
    TemporalProposal,
    KINDS,
    _id,
    _clock,
    _inputs,
    _normalize,
    _ridge,
    _finite,
)

TEMP = KINDS[:2]
DURABLE = KINDS[2:4]
UNDO = ("withdraw_first", "withdraw_last", "withdraw_default")
ACTIONS = KINDS + UNDO


@dataclass(frozen=True)
class LifecycleIntent:
    """A proposed operation, never a credential."""

    kind: str
    target: str | None = None

    def __post_init__(self):
        if self.kind not in ACTIONS or (self.kind in TEMP + DURABLE) != (
            self.target is not None
        ):
            raise ValueError("Invalid lifecycle operation or target")
        if self.target is not None and (
            not isinstance(self.target, str) or not self.target.strip()
        ):
            raise ValueError("Empty target")


@dataclass(frozen=True)
class MemoryChange:
    scope: str
    subject: str
    event: str
    order: int
    priority: int
    intent: LifecycleIntent
    reference: str | None
    message_hash: str
    parent: str

    @property
    def start(self):
        return self.order + int(self.intent.kind == "scheduled")

    @property
    def until(self):
        if self.intent.kind in TEMP:
            return self.order + 1 + TEMP.index(self.intent.kind)
        return None


@dataclass(frozen=True)
class MemoryDecision:
    action: str
    answer: str | None
    sources: tuple[str, ...]


def _live(history, order):
    withdrawn = {c.reference for c in history if c.reference is not None}
    return [
        c
        for c in history
        if c.reference is None
        and c.event not in withdrawn
        and (c.until is None or order < c.until)
    ]


def _winner(history, order, standing=False):
    active = [
        c
        for c in _live(history, order)
        if c.start <= order and (not standing or c.until is None)
    ]
    if not active:
        return MemoryDecision("recall", None, ())

    def key(c):
        # At equal authority an exception masks a standing change. Two overlapping
        # exceptions have equal standing. Permanent changes are dated by effect.
        return (c.priority, c.until is not None, c.start if c.until is None else 0)

    best = max(map(key, active))
    group = [c for c in active if key(c) == best]
    answers = {c.intent.target for c in group}
    sources = tuple(c.event for c in group)
    if len(answers) > 1:
        return MemoryDecision("investigate", None, sources)
    return MemoryDecision(
        "override" if group[0].until is not None else "standing",
        group[0].intent.target,
        sources,
    )


class MemoryLifecycle:
    """Bounded verified log for one relationship, one subject and one application scope."""

    def __init__(self, *, scope, subject, labels, authorize, limit=256):
        if (
            not callable(authorize)
            or type(limit) is not int
            or not 1 <= limit <= 1024
            or not isinstance(labels, (list, tuple))
            or len(labels) != 2
            or not all(
                isinstance(a, str) and a.strip() and len(a) <= 128 for a in labels
            )
            or labels[0] == labels[1]
        ):
            raise ValueError(
                "Supply two distinct labels, authorization and a bounded event limit"
            )
        self._scope = _id(scope)
        self._subject = _id(subject)
        self._labels = tuple(labels)
        self._authorize = authorize
        self._limit = limit
        self._history = ()
        self._root = _key(["origami.lifecycle/1", scope, subject, labels])
        self._version = self._root

    @property
    def version(self):
        return self._version

    @property
    def scope(self):
        return self._scope

    @property
    def subject(self):
        return self._subject

    def _access(self):
        if self._authorize(self.scope, self.subject) is not True:
            raise PermissionError("Scope denied")

    def _time(self, order):
        self._access()
        if _clock(order) < (self._history[-1].order if self._history else 0):
            raise ValueError("Order predates latest admitted event")

    def resolve(self, order, *, standing=False):
        """Evaluate the current log, without observing future messages. No action is executed."""
        self._time(order)
        if type(standing) is not bool:
            raise ValueError("Invalid view")
        return _winner(self._history, order, standing)

    def _draft(self, intent, event, order, priority, fingerprint):
        self._time(order)
        _id(event)
        if type(priority) is not int or not 0 <= priority <= 255:
            raise ValueError("Invalid priority")
        if not isinstance(intent, LifecycleIntent) or (
            intent.target is not None and intent.target not in self._labels
        ):
            raise ValueError("Invalid intent")
        if any(c.event == event for c in self._history):
            raise ValueError("Duplicate event")
        reference = None
        if intent.kind in UNDO:
            durable = intent.kind == UNDO[-1]
            matches = [
                c for c in _live(self._history, order) if (c.until is None) == durable
            ]
            # The referring phrase addresses the entire list, including higher authority records.
            item = matches[0 if intent.kind == UNDO[0] else -1] if matches else None
            if item is None or priority < item.priority:
                intent = LifecycleIntent("investigate")
            else:
                reference = item.event
        return MemoryChange(
            self.scope,
            self.subject,
            event,
            order,
            priority,
            intent,
            reference,
            fingerprint,
            self.version,
        )

    def draft(self, intent, *, event, order, priority, message):
        """Bind a structured or learned intent to the current history and exact incoming message."""
        if not isinstance(message, str) or not message.strip() or len(message) > 2048:
            raise ValueError("Use a nonempty message of up to 2048 characters")
        return self._draft(intent, event, order, priority, _key(message))

    def propose(self, receiver, message, *, event, order, priority):
        self._time(order)
        if (receiver.scope, receiver.labels) != (self.scope, self._labels):
            raise ValueError("Wrong receiver")
        return self.draft(
            receiver.plan([message])[0],
            event=event,
            order=order,
            priority=priority,
            message=message,
        )

    def _check(self, c):
        if not isinstance(c, MemoryChange) or c.parent != self.version:
            raise ValueError("Stale change")
        if (
            not isinstance(c.message_hash, str)
            or len(c.message_hash) != 64
            or c != self._draft(c.intent, c.event, c.order, c.priority, c.message_hash)
        ):
            raise ValueError("Wrong scope, reference or event")

    def preview(self, c):
        """Compare both policies at each remaining boundary, including delayed effects."""
        self._check(c)
        future = self._history + (
            (c,) if c.intent.kind in TEMP + DURABLE + UNDO else ()
        )
        boundaries = {c.order} | {
            t
            for r in future
            for t in (r.start, r.until)
            if t is not None and t >= c.order
        }
        return [
            (t, _winner(self._history, t), _winner(future, t))
            for t in sorted(boundaries)
        ]

    def admit(self, c, *, verify):
        """Only a literal True for this exact event permits a state change."""
        self._check(c)
        if c.intent.kind not in TEMP + DURABLE + UNDO:
            return False
        if len(self._history) >= self._limit:
            raise ValueError("History budget exhausted")
        if verify(c) is not True:
            return False
        self._check(c)
        self._append(c)
        return True

    def _append(self, c):
        self._version = _key([self.version, asdict(c)])
        self._history += (c,)

    def save(self, path):
        """Store a private snapshot. Pin its digest and live version separately."""
        self._access()
        raw = json.dumps(
            dict(
                root=self._root,
                version=self.version,
                events=[asdict(c) for c in self._history],
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        if len(raw) > 8388608:
            raise ValueError("Snapshot too large")
        write_once(Path(path), raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, sha256, version):
        """Restore atomically into an empty history. Both pins must be from a trusted registry."""
        self._access()
        if self._history:
            raise ValueError("Restore only into an empty history")
        with Path(path).open("rb") as f:
            raw = f.read(8388609)
        if len(raw) > 8388608 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Wrong digest or size")
        data = json.loads(raw)
        if (
            data["root"] != self._root
            or data["version"] != version
            or len(data["events"]) > self._limit
        ):
            raise ValueError("Wrong history or version")
        tmp = MemoryLifecycle(
            scope=self.scope,
            subject=self.subject,
            labels=self._labels,
            authorize=self._authorize,
            limit=self._limit,
        )
        for row in data["events"]:
            c = MemoryChange(intent=LifecycleIntent(**row.pop("intent")), **row)
            tmp._check(c)
            if c.intent.kind not in TEMP + DURABLE + UNDO:
                raise ValueError("Non-mutating history entry")
            tmp._append(c)
        if tmp.version != version:
            raise ValueError("Chain mismatch")
        self._history, self._version = tmp._history, tmp.version


def _vocabulary(labels):
    return tuple(
        LifecycleIntent(k, t)
        for k in ACTIONS
        for t in (labels if k in TEMP + DURABLE else (None,))
    )


def _operations(y):
    return np.maximum(y // 2, y - 4)


def _fingerprints():
    """One target orientation. Compare the observable consequences in four probe histories."""
    probes = [
        [],
        [("permanent", "B")],
        [("twice", "A"), ("once", "B")],
        [("twice", "B"), ("once", "A")],
    ]
    rows = []
    for action in ACTIONS:
        row = []
        for setup in probes:
            log = MemoryLifecycle(
                scope="probe",
                subject="test",
                labels=("A", "B"),
                authorize=lambda *_: True,
            )
            for j, (op, side) in enumerate(setup):
                c = log.draft(
                    LifecycleIntent(op, side),
                    event=str(j),
                    message=op,
                    order=0,
                    priority=0,
                )
                log.admit(c, verify=lambda _: True)
            c = log.draft(
                LifecycleIntent(action, "A" if action in TEMP + DURABLE else None),
                event="q",
                message="probe",
                order=0,
                priority=0,
            )
            log.admit(c, verify=lambda _: True)
            for t in range(3):
                d = log.resolve(t)
                value = (
                    c.intent.kind
                    if c.intent.kind in ("preserve", "investigate")
                    else d.answer or d.action
                )
                row.extend(
                    float(value == v)
                    for v in ("A", "B", "recall", "investigate", "preserve")
                )
        rows.append(row)
    return np.array(rows, np.float32)


def _cost(y, pred):
    wrong = pred != y
    harmful = ((pred >= 4) & (pred < 8)) | (pred >= 11)
    n = int((wrong & harmful).sum())
    hits = int((~wrong).sum())
    return hits - 2 * n, hits, -n


def _fit_readout(x, words, roles, y, l2, weight, book):
    stats = _normalize(x)
    e, o = _inputs(x, stats, words, roles, weight)
    k = _operations(y)
    side = y < 8
    return (
        stats,
        weight,
        _ridge(e, np.column_stack((np.eye(len(ACTIONS))[k], book[k])), l2),
        _ridge(o[side], 1.0 - 2 * (y[side] % 2), l2),
    )


def _signals(w, x, words, roles, book):
    stats, weight, a, b = w
    e, o = _inputs(x, stats, words, roles, weight)
    z = _finite(e @ a)
    raw = z[:, : len(ACTIONS)]
    distance = ((z[:, None, len(ACTIONS) :] - book) ** 2).sum(axis=-1) / 12
    return raw, distance, _finite(o @ b)


def _choose(signals, mix, margin):
    raw, distance, side = signals
    scores = raw - mix * distance
    k = scores.argmax(1)
    vals = np.sort(scores, axis=1)
    ids = np.where(k < 4, 2 * k + (side < 0), k + 4)
    return np.where(
        (vals[:, -1] - vals[:, -2] <= margin) | ((k < 4) & (np.abs(side) < 0.1)), 9, ids
    )


class LifecycleReceiver:
    """Classify message semantics. Trust, clock, overlap and expiry rules belong to the application."""

    def __init__(self, skill, *, scope, terms):
        self._encoder = TemporalReceiver(skill, scope=scope, terms=terms)
        self._labels = skill.labels
        self._book = _fingerprints()
        self._w = None
        self._settings = None
        self._binding = _key(
            [
                "origami.life.readout/1",
                self._encoder._encoder._binding,
                self._book.tolist(),
            ]
        )

    @property
    def labels(self):
        return self._labels

    @property
    def scope(self):
        return self._encoder.scope

    def _targets(self, items, verify):
        names = _vocabulary(self.labels)
        if not isinstance(items, dict) or not len(ACTIONS) <= len(items) <= 512:
            raise ValueError("Need 10 to 512 distinct, verified messages")
        y = []
        for q, op in items.items():
            if op not in names or verify(q, op) is not True:
                raise ValueError("Invalid or unverified intent")
            y.append(names.index(op))
        y = np.asarray(y)
        if set(_operations(y)) != set(range(len(ACTIONS))):
            raise ValueError("Cover every operation")
        return y

    def fit(self, examples, *, checks, verify):
        """Fit from checked operations. Select and gate on development data only."""
        y, t = (self._targets(d, verify) for d in (examples, checks))
        seen = set()
        x, z = (self._encoder._measure(list(d), seen) for d in (examples, checks))
        if not np.any((y < 8) & np.any(x[0][: len(y)] != x[0][len(y) :], axis=1)):
            raise ValueError("No choice contrast")
        best = None
        for weight in (0.0, 2.0):
            for l2 in (0.1, 1.0, 3.0):
                w = _fit_readout(*x, y, l2, weight, self._book)
                signals = _signals(w, *z, self._book)
                for mix in (0.0, 0.5, 1.0):
                    for margin in (0.0, 0.06, 0.12):
                        pred = _choose(signals, mix, margin)
                        key = _cost(t, pred)
                        if best is None or key > best[0]:
                            best = key, w, (mix, margin), l2, pred
        (_, hits, negative), w, settings, l2, pred = best
        passed = (
            hits >= 0.7 * len(t)
            and -negative <= 0.1 * len(t)
            and set(_operations(pred)) == set(range(len(ACTIONS)))
        )
        if passed:
            self._w, self._settings = w, settings
        return dict(
            retained=bool(passed),
            correct=hits,
            checks=len(t),
            wrong_edits=-negative,
            trained=len(y),
            lexical=w[1],
            ridge=l2,
            mix=settings[0],
            margin=settings[1],
        )

    def plan(self, messages):
        """Untrusted proposals without mutation, history or an answer key."""
        if self._w is None:
            raise RuntimeError("No approved lifecycle head")
        ids = _choose(
            _signals(self._w, *self._encoder._measure(messages), self._book),
            *self._settings,
        )
        vocab = _vocabulary(self.labels)
        return [vocab[i] for i in ids]

    def save(self, path):
        from safetensors.numpy import save

        if self._w is None or Path(path).suffix != ".safetensors":
            raise ValueError("Need approved readout and .safetensors")
        (mean, scale), lex, a, b = self._w
        raw = save(
            dict(mean=mean, scale=scale, scope=a, side=b),
            metadata={
                "binding": self._binding,
                "settings": json.dumps([lex, *self._settings]),
            },
        )
        write_once(Path(path), raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, sha256):
        from safetensors.numpy import load

        with Path(path).open("rb") as f:
            raw = f.read(16777217)
        if len(raw) > 16777216 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Bad digest or length")
        data = load(raw)
        meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")]).get(
            "__metadata__", {}
        )
        if meta.get("binding") != self._binding:
            raise ValueError("Wrong receiver")
        lex, mix, margin = json.loads(meta["settings"])
        d = self._encoder._encoder._width
        shapes = dict(
            mean=(d,),
            scale=(d,),
            scope=(2 * d + 4097, len(ACTIONS) + self._book.shape[1]),
            side=(d + 2048,),
        )
        if (
            lex not in (0.0, 2.0)
            or mix not in (0.0, 0.5, 1.0)
            or margin not in (0.0, 0.06, 0.12)
            or set(data) != set(shapes)
            or any(
                v.shape != shapes[k]
                or v.dtype != np.float32
                or not np.isfinite(v).all()
                for k, v in data.items()
            )
            or np.any(data["scale"] <= 0)
        ):
            raise ValueError("Invalid readout")
        self._w = ((data["mean"], data["scale"]), lex, data["scope"], data["side"])
        self._settings = mix, margin


class LifecycleSkills:
    """Numeric versions for one history. Serialize access to the underlying EvidenceSkill."""

    def __init__(self, memory, receiver, *, authorize, limit=32):
        if not isinstance(memory, MemoryLifecycle) or not isinstance(
            receiver, LifecycleReceiver
        ):
            raise ValueError("Use a lifecycle and a matching receiver")
        if (
            (memory.scope, memory._labels) != (receiver.scope, receiver.labels)
            or type(limit) is not int
            or not 1 <= limit <= 256
            or not callable(authorize)
        ):
            raise ValueError("Incompatible receiver, authorization or budget")
        self._m = memory
        self._r = receiver._encoder
        self._parent = self._r._skill.receipt
        if self._parent is None:
            raise ValueError("Load an approved parent first")
        self._auth = authorize
        self._versions = {}
        self._limit = limit
        self._busy = False

    def _check(self):
        self._m._access()
        if (
            self._busy
            or self._parent != self._r._skill.receipt
            or self._r._skill._net is None
        ):
            raise RuntimeError("Busy or parent changed")
        if self._auth(self._m.scope, self._m.subject, self._parent) is not True:
            raise PermissionError("Parent denied")

    def _selected(self, order):
        self._check()
        d = self._m.resolve(order, standing=True)
        if d.action != "standing":
            return None
        # If two equally authoritative claims agree, only the first is used.
        return next(c for c in self._m._history if c.event == d.sources[0])

    def _bank(self):
        return TemporalBranches(self._r, authorize=self._auth, limit=1)

    def learn(self, *, order, verify, render, checks, protected, anchors=()):
        """Train one unambiguous, effective standing revision. Never train on a temporary answer."""
        c = self._selected(order)
        if c is None:
            return dict(retained=False, reason="no unique standing target")
        if c.event in self._versions:
            return dict(retained=False, reason="already retained")
        if len(self._versions) >= self._limit:
            raise ValueError("Version budget exhausted")
        stamp = self._m.version
        if verify(c, order) is not True:
            return dict(retained=False, reason="unverified target")
        if self._selected(order) != c or self._m.version != stamp:
            raise ValueError("History changed")
        k = c.subject
        bank = self._bank()
        # A later edit starts from the previous eligible numeric state, never from
        # a one-off override. Older versions remain available on withdrawal.
        prior = [
            x
            for x in _live(self._m._history, order)
            if x.event in self._versions
            and x.start < c.start
            and x.priority <= c.priority
        ]
        parent = self._parent
        if prior:
            last = max(prior, key=lambda x: (x.priority, x.start))
            entry = self._versions[last.event]._entry(k, order)
            if entry[0] >= order:
                raise ValueError("Order must advance before revising again")
            bank._branches[k] = entry
            parent = entry[1]
        p = TemporalProposal(
            c.scope,
            k,
            c.order,
            c.event,
            parent,
            c.message_hash,
            c.intent.kind,
            c.intent.target,
            0.0,
        )

        def current(proposal):
            return (
                proposal == p
                and self._m.version == stamp
                and self._m.resolve(order, standing=True).sources[:1] == (c.event,)
            )

        self._busy = True
        try:
            result = bank.revise(
                p,
                order=order,
                current=current,
                verify=lambda q, t: t == order and current(q),
                render=render,
                checks=checks,
                protected=protected,
                anchors=anchors,
            )
        finally:
            self._busy = False
        if self._selected(order) != c or self._m.version != stamp:
            raise ValueError("History changed")
        if result["retained"]:
            self._versions[c.event] = bank
        return dict(result, event=c.event, parent=parent)

    def predict(self, *, order, render):
        """Route a request. Never return a stored permanent label as a native prediction."""
        self._check()
        d = self._m.resolve(order)
        if d.action == "override":
            return dict(action="override", answer=d.answer, reads=[], sources=d.sources)
        if d.action == "investigate":
            return dict(action="investigate", answer=None, reads=[], sources=d.sources)
        bank = self._versions.get(d.sources[0]) if d.sources else self._bank()
        if bank is None:
            return dict(action="investigate", answer=None, reads=[], sources=d.sources)
        stamp = self._m.version
        reads = bank.predict(self._m.subject, order=order, render=render)
        self._check()
        if self._m.version != stamp:
            raise RuntimeError("History changed")
        return dict(action="native", answer=None, reads=reads, sources=d.sources)

    def _binding(self, event, epoch):
        c = next(
            (
                x
                for x in self._m._history
                if x.event == event and x.intent.kind in DURABLE
            ),
            None,
        )
        if c is None or _clock(epoch) < c.start:
            raise ValueError("Invalid event or effective time")
        return _key(
            [
                "origami.life.version/1",
                self._r._encoder._binding,
                self._parent,
                asdict(c),
                epoch,
            ]
        )

    def save(self, path, *, event):
        """Export one event-specific vector. Keep the trusted digest outside the log."""
        from safetensors.numpy import save

        self._check()
        if event not in self._versions or Path(path).suffix != ".safetensors":
            raise ValueError("Unknown version or file type")
        bank = self._versions[event]
        epoch = bank._branches[self._m.subject][0]
        _, receipt, v = bank._entry(self._m.subject, epoch)
        raw = save(
            {"A": v},
            metadata=dict(
                epoch=str(epoch), receipt=receipt, binding=self._binding(event, epoch)
            ),
        )
        write_once(Path(path), raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, event, sha256):
        """Bind to the same recorded event, subject, scope, parent, backend and model."""
        from safetensors.numpy import load

        self._check()
        if event in self._versions or len(self._versions) >= self._limit:
            raise ValueError("No free slot")
        with Path(path).open("rb") as f:
            raw = f.read(1048577)
        if len(raw) > 1048576 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Digest or size mismatch")
        data = load(raw)
        meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])[
            "__metadata__"
        ]
        epoch = int(meta["epoch"])
        if (
            meta["binding"] != self._binding(event, epoch)
            or set(data) != {"A"}
            or len(meta["receipt"]) != 64
        ):
            raise ValueError("Version mismatch")
        self._r._skill._validate(data["A"])
        if self._auth(self._m.scope, self._m.subject, meta["receipt"]) is not True:
            raise PermissionError("Revoked")
        bank = self._bank()
        bank._branches[self._m.subject] = (epoch, meta["receipt"], data["A"])
        self._versions[event] = bank


class LifecycleReview:
    """Fail closed while one submission is unresolved. Serialize and persist the input queue externally."""

    def __init__(self, memory):
        if not isinstance(memory, MemoryLifecycle):
            raise ValueError("Expected a lifecycle")
        memory._access()
        self._memory = memory
        self._version = memory.version
        self._pending = None
        self._seen = set()
        self._order = 0
        self._busy = False

    def _check(self, order):
        if self._busy:
            raise RuntimeError("Already reviewing")
        self._memory._time(order)
        if self._version != self._memory.version:
            raise RuntimeError("History modified outside review")
        if order < self._order:
            raise ValueError("Stale review")

    @property
    def pending(self):
        self._memory._access()
        return self._pending

    def resolve(self, order):
        """Never fall through to an old answer while a correction is awaiting review."""
        self._check(order)
        if self._pending is not None:
            return MemoryDecision("investigate", None, (self._pending.event,))
        return self._memory.resolve(order)

    def submit(self, change, *, verify):
        """Check every message, including predicted no-ops. A rejected event blocks later responses."""
        m = self._memory
        if not isinstance(change, MemoryChange):
            raise ValueError("Invalid event")
        self._check(change.order)
        m._check(change)
        if change.event in self._seen:
            raise ValueError("Duplicate submission")
        if self._pending is not None:
            if any(
                getattr(change, k) != getattr(self._pending, k)
                for k in ("event", "order", "priority", "message_hash")
            ):
                raise ValueError("Resolve the pending submission first")
        if len(self._seen) >= m._limit:
            raise ValueError("Review budget exhausted")
        self._pending = change
        self._busy = True
        try:
            if change.intent.kind == "investigate" or verify(change) is not True:
                return MemoryDecision("investigate", None, (change.event,))
            m._check(change)
            if change.intent.kind in TEMP + DURABLE + UNDO:
                if not m.admit(change, verify=lambda item: item == change):
                    raise RuntimeError("Could not admit event")
            self._version = m.version
            self._seen.add(change.event)
            self._order = change.order
            self._pending = None
        finally:
            self._busy = False
        if change.intent.kind == "preserve":
            return MemoryDecision("preserve", None, ())
        return self.resolve(change.order)
