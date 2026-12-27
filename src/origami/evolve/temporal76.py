"""Predict response paths under two prior states. Only checked durable paths may revise a skill."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
import numpy as np

from .applicability75 import ApplicabilityRouter, _normalize, _views, _ridge, _roles
from .engram import _finite
from .engram_memory import unit
from .imprint74 import _fit
from .internalize74 import _text
from .job import _key

KINDS = ("once", "twice", "permanent", "scheduled", "usual", "investigate", "preserve")
# Each row says whether the named choice replaces the default at ages 0, 1 and 2+.
_PATHS = ((1, 0, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1), (0, 0, 0))
_CODES = np.array([*(_PATHS), (0, 0, 0), (0, 0, 0)], dtype=np.float32)


def _profiles(labels):
    for j, path in enumerate(_PATHS):
        for a in labels if j < 4 else (None,):
            yield tuple((a, a) if override else labels for override in path)
    for k in KINDS[-2:]:
        yield ((k, k),) * 3


def _words(messages, swap):
    """Hashed, endpoint-neutral unigrams and bigrams. No temporal dictionary."""
    x = np.zeros((len(messages), 4096), np.float32)
    for row, q in zip(x, messages):
        tokens = re.findall(
            r"[\w']+|@", swap.pattern.sub(" @ ", q.casefold().replace("@", " "))
        )
        for w in tokens + [" ".join(a) for a in zip(tokens, tokens[1:])]:
            code = int.from_bytes(
                hashlib.blake2s(w.encode(), digest_size=4).digest(), "little"
            )
            row[code % 4096] += 1 if code < 2**31 else -1
    return unit(x)


def _inputs(x, stats, words, roles, strength):
    e, o = _views(x, *stats)
    return np.column_stack((e, strength * words)), np.column_stack((o, 2 * roles))


def _learn(x, words, roles, y, ridge, strength):
    stats = _normalize(x)
    e, o = _inputs(x, stats, words, roles, strength)
    k = np.maximum(y // 2, y - 4)
    selected = k < 4
    return (
        stats,
        strength,
        _ridge(e, np.column_stack((np.eye(7)[k], _CODES[k])), ridge),
        _ridge(o[selected], 1.0 - 2 * (y[selected] % 2), ridge),
    )


def _read(weights, x, words, roles):
    stats, strength, a, b = weights
    e, o = _inputs(x, stats, words, roles, strength)
    raw = _finite(e @ a)
    # Reward an agreement on the replacement pattern at each horizon.
    match = -np.mean((raw[:, None, 7:] - _CODES[None]) ** 2, axis=-1)
    return raw[:, :7], match, _finite(o @ b)


def _decide(raw, match, side, mix, gap):
    scores = raw + mix * match
    k = scores.argmax(1)
    v = np.sort(scores, axis=1)
    margin = v[:, -1] - v[:, -2]
    index = np.where(k < 4, k * 2 + (side < 0), k + 4)
    return (
        np.where((margin <= gap) | ((k < 4) & (np.abs(side) < 0.1)), 9, index),
        margin,
    )


def _loss(pred, y):
    hits = int((pred == y).sum())
    bad = int(((pred != y) & (pred >= 4) & (pred < 8)).sum())
    other = int(((pred != y) & (pred < 4)).sum())
    return hits, bad, other


def _select(x, words, roles, y, z, devwords, devroles, t):
    best = None
    for strength in (0.0, 2.0):
        for ridge in (0.1, 1.0, 3.0):
            w = _learn(x, words, roles, y, ridge, strength)
            raw = _read(w, z, devwords, devroles)
            for mix in (0.0, 0.75):
                for gap in (0.0, 0.08, 0.16):
                    pred, _ = _decide(*raw, mix, gap)
                    hits, bad, other = _loss(pred, t)
                    key = (hits - 4 * bad - other, hits, -bad)
                    if best is None or key > best[0]:
                        best = (
                            key,
                            w,
                            (mix, gap),
                            dict(
                                correct=hits,
                                false_writes=bad,
                                wrong_exceptions=other,
                                lexical_weight=strength,
                                ridge=ridge,
                                mix=mix,
                                gap=gap,
                            ),
                        )
    return best[1:]


def _id(value):
    if _text(value) != value:
        raise ValueError("Use canonical identifiers")
    return value


def _clock(t):
    if type(t) is not int or t < 0:
        raise ValueError("Use nonnegative integer order numbers")
    return t


@dataclass(frozen=True)
class TemporalProposal:
    """An untrusted prediction for one subject and event. This never authorizes a write."""

    scope: str
    subject: str
    order: int
    event: str
    parent: str | None
    message_hash: str
    kind: str
    target: str | None
    margin: float

    def __post_init__(self):
        for value in (self.scope, self.subject, self.event):
            _id(value)
        _clock(self.order)
        if (
            self.kind not in KINDS
            or (self.kind in KINDS[:4]) != (self.target is not None)
            or not np.isfinite(self.margin)
            or self.margin < 0
        ):
            raise ValueError("Invalid path")
        if self.target is not None:
            _text(self.target)

    def at(self, order):
        """Return the operation for a trusted order counter. Expiry falls back to the current default."""
        age = _clock(order) - self.order
        if age < 0:
            raise ValueError("Order predates the observation")
        if self.kind in KINDS[-2:]:
            return self.kind
        if not _PATHS[KINDS.index(self.kind)][min(age, 2)]:
            return "usual"
        return "revise" if self.kind in ("permanent", "scheduled") else "override"


class TemporalReceiver:
    """Learn a three-horizon binary response surface on a frozen EvidenceSkill."""

    def __init__(self, skill, *, scope, terms):
        self._encoder = ApplicabilityRouter(skill, scope=_id(scope), terms=terms)
        self._skill = skill
        self._weights = None
        self._settings = None

    @property
    def scope(self):
        return self._encoder.scope

    def _measure(self, messages, seen=None):
        r = self._encoder
        return (
            r._encode(messages, seen),
            _words(messages, r._swap),
            _roles(messages, r._swap),
        )

    def _targets(self, rows, verify):
        profiles = list(_profiles(self._skill.labels))
        if not isinstance(rows, dict) or not 7 <= len(rows) <= 512:
            raise ValueError("Supply 7 to 512 verified messages")
        y = []
        for q, response in rows.items():
            if not isinstance(q, str) or response not in profiles:
                raise ValueError("Unknown temporal response profile")
            for age, pair in enumerate(response):
                for default, result in zip(self._skill.labels, pair):
                    if verify(q, age, default, result) is not True:
                        raise ValueError("Unverified outcome")
            y.append(profiles.index(response))
        y = np.array(y)
        if set(np.maximum(y // 2, y - 4)) != set(range(7)):
            raise ValueError("Cover every temporal behavior")
        return y

    def fit(self, examples, *, checks, verify):
        """Select on development responses. A failed development gate retains the prior head."""
        y, t = (self._targets(d, verify) for d in (examples, checks))
        seen = set()
        x = self._measure(list(examples), seen)
        z = self._measure(list(checks), seen)
        if not np.any((y < 8) & np.any(x[0][: len(y)] != x[0][len(y) :], axis=1)):
            raise ValueError("No endpoint contrast")
        w, settings, info = _select(*x, y, *z, t)
        pred, _ = _decide(*_read(w, *z), *settings)
        ok = (
            info["correct"] / len(t) >= 0.65
            and info["false_writes"] / len(t) <= 0.05
            and set(np.maximum(pred // 2, pred - 4)) == set(range(7))
        )
        if ok:
            self._weights, self._settings = w, settings
        return dict(info, retained=bool(ok), training=len(y), checks=len(t))

    def plan(self, messages):
        """Score raw messages. The margins are score differences, not probabilities."""
        if self._weights is None:
            raise RuntimeError("No validated temporal receiver")
        raw = _read(self._weights, *self._measure(messages))
        indices, margins = _decide(*raw, *self._settings)
        return [
            dict(
                kind=KINDS[max(i // 2, i - 4)],
                target=self._skill.labels[i % 2] if i < 8 else None,
                margin=float(g),
                profile=list(_profiles(self._skill.labels))[i],
            )
            for i, g in zip(indices, margins)
        ]

    def propose(self, message, *, subject, scope, order, event, authorize):
        """Bind a single prediction to a trusted subject, parent and order."""
        parent = self._skill.receipt
        _clock(order)
        _id(event)
        if scope != self.scope or authorize(scope, _id(subject), parent) is not True:
            raise PermissionError("Operation outside authorized scope")
        p = self.plan([message])[0]
        return TemporalProposal(
            scope,
            subject,
            order,
            event,
            parent,
            _key(message),
            p["kind"],
            p["target"],
            p["margin"],
        )

    def _check(self, p, authorize, current):
        if (
            not isinstance(p, TemporalProposal)
            or p.scope != self.scope
            or (p.target is not None and p.target not in self._skill.labels)
        ):
            raise ValueError("Proposal outside receiver")
        if self._skill._net is None:
            raise RuntimeError("Closed skill")
        if authorize(p.scope, p.subject, p.parent) is not True:
            raise PermissionError("Unauthorized")
        if current(p) is not True or p.parent != self._skill.receipt:
            raise ValueError("Stale or superseded event")

    def resolve(self, p, *, order, authorize, current, render, minimum=5.0):
        """Resolve one event in review mode. No automatic writes or execution."""
        self._check(p, authorize, current)
        op = p.at(order)
        if op == "usual":
            if p.parent is None:
                return dict(action="investigate", answer=None)
            return self._skill.recall(
                p.subject,
                render=render,
                authorize=lambda subject, receipt: authorize(
                    self.scope, subject, receipt
                ),
                minimum=minimum,
            )
        if op == "revise":
            return dict(action="verify", answer=None)
        return dict(action=op, answer=p.target if op == "override" else None)

    def revise(
        self,
        p,
        *,
        order,
        authorize,
        current,
        verify,
        render,
        checks,
        protected,
        anchors=(),
        project=True,
    ):
        """Try one bounded update of a previously approved skill. Require authoritative scope and outcome checks."""
        self._check(p, authorize, current)
        m = self._skill
        if p.at(order) != "revise" or p.parent is None:
            return dict(retained=False, reason="no effective durable change")
        if type(project) is not bool:
            raise ValueError("Use boolean project")
        if verify(p, order) is not True:
            return dict(retained=False, reason="unverified change")
        self._check(p, authorize, current)
        train = render(p.subject)
        self._check(p, authorize, current)
        if any(
            not isinstance(x, (list, tuple)) or not lower <= len(x) <= upper
            for x, lower, upper in [
                (train, 2, 64),
                (checks, 1, 64),
                (protected, 1, 512),
                (anchors, 0, 512),
            ]
        ):
            raise ValueError(
                "Require distinct teaching, validation and retention prompts"
            )
        seen = set()
        x, h, _ = m._run(train, capture=True, seen=seen)
        g, _, old = m._run(protected, m._active, capture=True, seen=seen)
        if anchors:
            g = np.vstack((g, m._run(anchors, capture=True, seen=seen)[0]))
        before = m._run(checks, m._active, seen=seen)
        v = m._active
        # The last MLP input does not depend on its own down projection.
        # Its existing contribution must stay in the residual when solving for the delta.
        current_h = h.astype(float) + np.outer(x @ v, m._axis / m._norm)
        signs = np.full(len(x), 1 if p.target == m.labels[0] else -1)
        delta = _fit(x, current_h, m._axis, signs, g if project else [], 10.0, 0.002)
        candidate = v + delta
        ratio = float(np.linalg.norm(candidate) / m._size)
        stats = dict(
            retained=False,
            relative=ratio,
            projected=project,
            guard_shift=float(np.max(np.abs(g @ delta))),
            checks=len(checks),
            protected=len(old),
        )
        if ratio > 0.25:
            return dict(stats, reason="weight limit")
        m._validate(candidate)
        after = m._run(checks, candidate)
        fresh = m._run(protected, candidate)
        changed = sum(
            a["answer"] != b["answer"] or a["top_id"] != b["top_id"]
            for a, b in zip(old, fresh)
        )
        correct = sum(r["answer"] == p.target for r in after)
        prior = sum(r["answer"] == p.target for r in before)
        stats.update(
            before=prior,
            after=correct,
            changed=changed,
            minimum_gap=min(abs(r["gap"]) for r in after),
        )
        if (
            changed
            or correct != len(after)
            or prior == correct
            or stats["minimum_gap"] < 1.0
        ):
            return dict(stats, reason="interference or insufficient verified gain")
        receipt = _key(
            [
                "origami.temporal/1",
                m._binding,
                asdict(p),
                order,
                train,
                checks,
                protected,
                anchors,
                stats,
                candidate.tolist(),
            ]
        )
        self._check(p, authorize, current)
        m._active, m._approved = candidate, receipt
        return dict(stats, retained=True, reason="verified")

    def save(self, path):
        """Export numeric readout parameters only. Keep the returned digest separately."""
        from pathlib import Path
        import json
        from safetensors.numpy import save
        from .artifacts import write_once

        if self._weights is None or Path(path).suffix != ".safetensors":
            raise ValueError("Use a validated receiver and .safetensors file")
        (mean, scale), strength, a, b = self._weights
        raw = save(
            dict(mean=mean, scale=scale, action=a, side=b),
            metadata={
                "binding": _key(["origami.temporal/1", self._encoder._binding]),
                "settings": json.dumps([strength, *self._settings]),
            },
        )
        write_once(path, raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, sha256):
        """Restore a receiver with a trusted digest and matching task, model and backend."""
        from pathlib import Path
        import json
        from safetensors.numpy import load

        with Path(path).open("rb") as f:
            raw = f.read(8388609)
        if len(raw) > 8388608 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Changed or oversized receiver")
        data = load(raw)
        meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")]).get(
            "__metadata__", {}
        )
        if meta.get("binding") != _key(["origami.temporal/1", self._encoder._binding]):
            raise ValueError("Receiver mismatch")
        strength, mix, gap = json.loads(meta["settings"])
        d = self._encoder._width
        sizes = dict(mean=(d,), scale=(d,), action=(2 * d + 4097, 10), side=(d + 2048,))
        if (
            strength not in (0.0, 2.0)
            or mix not in (0.0, 0.75)
            or gap not in (0.0, 0.08, 0.16)
            or set(data) != set(sizes)
            or any(
                w.shape != sizes[k] or w.dtype != np.float32 or not np.isfinite(w).all()
                for k, w in data.items()
            )
            or np.any(data["scale"] <= 0)
        ):
            raise ValueError("Invalid temporal head")
        self._weights = (
            (data["mean"], data["scale"]),
            strength,
            data["action"],
            data["side"],
        )
        self._settings = (mix, gap)


class TemporalBranches:
    """Per-subject numeric revisions with a pinned parent. Use a single serialized worker."""

    def __init__(self, receiver, *, authorize, limit=128):
        if (
            not isinstance(receiver, TemporalReceiver)
            or receiver._skill.receipt is None
            or not callable(authorize)
        ):
            raise ValueError("Need an approved parent skill and authorization callback")
        if type(limit) is not int or not 1 <= limit <= 1024:
            raise ValueError("Use 1 to 1024 branches")
        self._r = receiver
        self._parent = receiver._skill.receipt
        self._authorize = authorize
        self._branches = {}
        self._limit = limit
        self._busy = False

    def _entry(self, subject, order):
        if self._busy:
            raise RuntimeError("Serialize all operations on a skill")
        _clock(order)
        m = self._r._skill
        entry = self._branches.get(_id(subject), (0, self._parent, m._active))
        if order < entry[0]:
            raise ValueError("Stale order")
        if self._authorize(self._r.scope, subject, entry[1]) is not True:
            raise PermissionError("Unauthorized")
        if m._net is None or m.receipt != self._parent:
            raise RuntimeError("Pinned skill unavailable")
        return entry

    def _call(self, subject, order, fn, *, commit=False):
        entry = self._entry(subject, order)
        m = self._r._skill
        if commit:
            if subject in self._branches:
                if order <= entry[0]:
                    raise ValueError("Use a later effective order")
            elif len(self._branches) >= self._limit:
                raise ValueError("Branch budget exhausted")
        original = m._active, m._approved
        self._busy = True
        try:
            m._active, m._approved = entry[2], entry[1]
            result = fn()
            if commit and result["retained"]:
                self._branches[subject] = (order, m.receipt, m._active)
                result = dict(result, receipt=m.receipt)
            return result
        finally:
            m._active, m._approved = original
            self._busy = False

    def propose(self, message, *, subject, order, event):
        """Read intent with the latest subject-specific receipt."""
        return self._call(
            subject,
            order,
            lambda: self._r.propose(
                message,
                subject=subject,
                order=order,
                event=event,
                scope=self._r.scope,
                authorize=self._authorize,
            ),
        )

    def resolve(self, p, *, order, current, render, minimum=5.0):
        """Handle an exception or return a proposal for checking. Never commit implicitly."""
        return self._call(
            p.subject,
            order,
            lambda: self._r.resolve(
                p,
                order=order,
                authorize=self._authorize,
                current=current,
                render=render,
                minimum=minimum,
            ),
        )

    def revise(
        self, p, *, order, current, verify, render, checks, protected, anchors=()
    ):
        """Train and admit only on the authorized subject. Restore the parent even on failure."""
        if p.at(order) != "revise":
            self._entry(p.subject, order)
            return dict(retained=False, reason="no effective durable change")
        return self._call(
            p.subject,
            order,
            lambda: self._r.revise(
                p,
                order=order,
                current=current,
                verify=verify,
                authorize=self._authorize,
                render=render,
                checks=checks,
                protected=protected,
                anchors=anchors,
            ),
            commit=True,
        )

    def predict(self, subject, *, order, render):
        """Inspect raw outputs for trusted renderings. The caller controls subject and operation."""
        entry = self._entry(subject, order)
        prompts = render(subject)
        if not isinstance(prompts, (tuple, list)) or not 1 <= len(prompts) <= 64:
            raise ValueError("Use one to 64 trusted prompts")
        if self._entry(subject, order)[1] != entry[1]:
            raise RuntimeError("Branch changed")
        return self._r._skill._run(prompts, entry[2], seen=set())

    def _binding(self, subject, order):
        return _key(
            [
                "origami.branches/1",
                self._r._encoder._binding,
                self._parent,
                subject,
                order,
            ]
        )

    def save(self, path, *, subject, order):
        """Export the current branch at its effective order. Store its digest in a trusted registry."""
        from pathlib import Path
        from safetensors.numpy import save
        from .artifacts import write_once

        epoch, receipt, v = self._entry(subject, order)
        if (
            subject not in self._branches
            or epoch != order
            or Path(path).suffix != ".safetensors"
        ):
            raise ValueError("Need a retained branch and its exact effective order")
        self._r._skill._validate(v)
        raw = save(
            {"A": v},
            metadata=dict(binding=self._binding(subject, order), receipt=receipt),
        )
        write_once(path, raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, subject, order, sha256):
        """Restore only to an empty slot using the trusted live version for this subject."""
        import json
        from pathlib import Path
        from safetensors.numpy import load

        self._entry(subject, order)
        if subject in self._branches or len(self._branches) >= self._limit:
            raise ValueError("No free slot")
        with Path(path).open("rb") as f:
            raw = f.read(1048577)
        if len(raw) > 1048576 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Invalid branch digest or size")
        data = load(raw)
        meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")]).get(
            "__metadata__", {}
        )
        if (
            meta.get("binding") != self._binding(subject, order)
            or set(data) != {"A"}
            or not re.fullmatch("[0-9a-f]{64}", meta.get("receipt", ""))
        ):
            raise ValueError("Wrong branch")
        self._r._skill._validate(data["A"])
        if self._authorize(self._r.scope, subject, meta["receipt"]) is not True:
            raise PermissionError("Revoked branch")
        self._branches[subject] = (order, meta["receipt"], data["A"])
        return meta["receipt"]

    def rollback(self, subject, *, order, receipt):
        """Drop a specified live branch and return to the pinned parent. Revoke its digest externally."""
        entry = self._entry(subject, order)
        if subject not in self._branches or receipt != entry[1]:
            raise ValueError("Unknown version")
        del self._branches[subject]
