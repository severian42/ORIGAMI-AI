"""Single-prompt receivers trained on crossed order and wording interventions."""

from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import math
import numpy as np
from .context_capture import CHANNELS
from .discovery import _name, _seal
from .receiver import _hash, _freeze

CONTEXT = ("last", "mean", "question", "local", "bridge", "focus", "joint")
STATIC = ("position", "lex_local", "lex_bridge")
BASE = (0.03, 0.3, 3.0)
EXTRA = (0.003, 0.1, 1.0)
# Columns: grand mean, within-format order, wording, order by wording.
_H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], float) / 2


@dataclass(frozen=True)
class _Data:
    ids: tuple
    groups: tuple
    y: np.ndarray
    z: np.ndarray
    h: np.ndarray

    def __post_init__(self):
        n = len(self.ids)
        if (
            not 1 <= n <= 512
            or len(set(self.ids)) != n
            or len(self.groups) != n
            or not all(_name(k) for k in (*self.ids, *self.groups))
        ):
            raise ValueError("Check source IDs and independent groups")
        if (
            self.y.shape != (n,)
            or self.y.dtype.kind not in "iu"
            or not np.isin(self.y, [0, 1]).all()
        ):
            raise ValueError("Expected one binary target per pair")
        if (
            self.z.shape not in ((2 * n, 2), (4 * n, 2))
            or self.h.ndim != 3
            or self.h.shape[:2] != (len(self.z), len(CHANNELS))
            or self.h.shape[2] < 1
            or self.h.size > 64000000
        ):
            raise ValueError("Check panel shapes")
        for x in (self.z, self.h):
            if (
                x.dtype.kind not in "fiu"
                or not np.isfinite(x).all()
                or np.abs(x).max() > 1e9
            ):
                raise ValueError("Expected finite features")

    @property
    def truth(self):
        return np.repeat(
            np.stack([self.y, 1 - self.y], axis=1),
            len(self.z) // (2 * len(self.y)),
            axis=0,
        ).reshape(-1)


def _validate(*panels):
    keys = set()
    groups = set()
    for i, b in enumerate(panels):
        if (
            len(set(b.groups)) < 8
            or len(b.ids) > (192 if i == 0 else 512)
            or b.h.shape[-1] != panels[0].h.shape[-1]
            or len(b.z) != len(b.ids) * (4 if i < 2 else 2)
            or groups.intersection(b.groups)
            or keys.intersection(b.ids)
        ):
            raise ValueError(
                "Use separate panels, at least eight groups each, two teaching and development forms, and one audit form"
            )
        keys.update(b.ids)
        groups.update(b.groups)


def _credit(pred, truth):
    a = (pred == truth).reshape(-1, 2)
    return dict(pairs=int(a.all(1).sum()), items=int(a.sum()), total=len(a))


def _key(r):
    return r["pairs"], r["items"]


def _classify(score):
    if not np.isfinite(score).all():
        raise ArithmeticError("Invalid prediction")
    return np.where(np.abs(score) <= 1e-8, -1, (score > 0).astype(int))


@dataclass(frozen=True)
class _Score:
    cut: float
    sign: int

    def predict(self, z, h):
        return _classify(self.sign * (z[:, 1].astype(float) - z[:, 0] - self.cut))

    def digest(self):
        return _seal([self.cut, self.sign])

    @property
    def size(self):
        return 0


def _incumbent(t, d):
    score = t.z[:, 1].astype(float) - t.z[:, 0]
    center = float(score.mean())
    pos = score[t.truth == 1].mean()
    readers = {
        "raw": _Score(0.0, 1),
        "calibrated": _Score(center, 1 if pos >= center else -1),
    }
    results = {k: _credit(r.predict(d.z, None), d.truth) for k, r in readers.items()}
    k = max(results, key=lambda a: _key(results[a]))
    return readers[k], k, results


def _channel(h, name):
    if name == "focus":
        return h[:, 3].astype(float) - h[:, 1]
    if name == "joint":
        return np.concatenate([h[:, i] for i in (0, 2, 3, 4)], 1).astype(float)
    return h[:, CHANNELS.index(name)].astype(float)


def _normalize(x, center):
    x = x - center
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-7)


def _kernel(k, kind):
    return k if kind == "linear" else k + 0.5 * k * k


def _penalty(kind):
    # The inverse metric in the dual system. Preserve the supervised contrast.
    if kind == "ridge":
        return np.eye(4)
    if kind != "contrast":
        raise ValueError("Unknown objective")
    return (_H / np.array([0.15, 1.0, 2.0, 2.0])) @ _H.T


def _solve(k, y, lam, objective, permutation=None):
    if len(y) % 4:
        raise ValueError("Expected two paired formats")
    regularizer = np.kron(np.eye(len(y) // 4), _penalty(objective))
    if permutation is not None:
        regularizer = regularizer[np.ix_(permutation, permutation)]
    return np.linalg.solve(k + lam * regularizer, y)


@dataclass(frozen=True, eq=False)
class _Readout:
    recipe: tuple
    center: np.ndarray
    ref: np.ndarray
    weights: np.ndarray

    def scores(self, h):
        source, kind, *_ = self.recipe
        x = _normalize(_channel(h, source), self.center)
        if kind == "linear":
            return x @ self.weights
        return _kernel(x @ self.ref.T, kind) @ self.weights

    def predict(self, z, h):
        return _classify(self.scores(h))

    def digest(self):
        return _seal(
            [
                self.recipe,
                [(v.shape, _hash(v)) for v in (self.center, self.ref, self.weights)],
            ]
        )

    @property
    def size(self):
        return self.center.nbytes + self.ref.nbytes + self.weights.nbytes


def _compile(t, recipe, *, wrong_pairs=False):
    source, kind, objective, reg = recipe
    features = _channel(t.h, source)
    mu = features.mean(0)
    x = _normalize(features, mu)
    y = 2.0 * t.truth - 1
    perm = None
    if wrong_pairs:
        # Offset reverse-view identity within each label stratum, keeping all rows and targets.
        perm = np.arange(len(y)).reshape(-1, 4)
        for v in (0, 1):
            group = np.flatnonzero(t.y == v)
            perm[np.ix_(group, [1, 3])] = perm[np.ix_(np.roll(group, 1), [1, 3])]
        perm = perm.reshape(-1)
    w = _solve(_kernel(x @ x.T, kind), y, reg, objective, perm)
    if kind == "linear":
        w = x.T @ w
        x = np.empty((0, 0))
    return _Readout(tuple(recipe), _freeze(mu), _freeze(x), _freeze(w))


def _grid(x, v, y, truth, name, objective, regs):
    k = x @ x.T
    r = v @ x.T
    options = []
    for kind in ("linear", "quadratic"):
        gram, cross = _kernel(k, kind), _kernel(r, kind)
        for reg in regs:
            w = _solve(gram, y, reg, objective)
            pred = _classify(cross @ w)
            options.append(
                dict(recipe=(name, kind, objective, reg), **_credit(pred, truth))
            )
    return options


def _search(t, d, sources, objective, regs):
    start = perf_counter()
    options = []
    for name in sources:
        raw = _channel(t.h, name)
        mu = raw.mean(0)
        x = _normalize(raw, mu)
        v = _normalize(_channel(d.h, name), mu)
        options.extend(_grid(x, v, 2.0 * t.truth - 1, d.truth, name, objective, regs))
    return dict(
        best=max(options, key=_key), trials=options, seconds=perf_counter() - start
    )


def _fit(t, d):
    _validate(t, d)
    base, incumbent, score = _incumbent(t, d)
    pools = dict(
        ordinary=_search(t, d, CONTEXT, "ridge", BASE),
        paired=_search(t, d, CONTEXT, "contrast", BASE),
    )
    name = max(pools, key=lambda k: _key(pools[k]["best"]))
    record = pools[name]["best"]
    reader = _compile(t, record["recipe"])
    if _key(_credit(reader.predict(d.z, d.h), d.truth)) != _key(record):
        raise ArithmeticError("Compiled receiver mismatch")
    return (
        base,
        reader,
        dict(
            scores=score,
            incumbent=incumbent,
            selected=name,
            search=pools,
            recipe=reader.recipe,
            bytes=reader.size,
            digest=reader.digest(),
        ),
    )


def _compare(y, old, new, groups):
    if y.shape != old.shape or y.shape != new.shape or y.shape != (len(groups) * 2,):
        raise ValueError("Audit pairs and groups must align")
    before = (old == y).reshape(-1, 2)
    after = (new == y).reshape(-1, 2)
    u = before.all(1)
    v = after.all(1)
    change = v.astype(int) - u
    _, ix = np.unique(groups, return_inverse=True)
    delta = np.bincount(ix.reshape(-1), weights=change)
    plus, minus = int((delta > 0).sum()), int((delta < 0).sum())
    n = plus + minus
    return dict(
        total=len(u),
        before=int(u.sum()),
        after=int(v.sum()),
        gain=float(change.mean()),
        wins=plus,
        losses=minus,
        p=float(sum(math.comb(n, k) for k in range(plus, n + 1)) / (1 << n)),
        rescued=int((after & ~before).sum()),
        broken=int((before & ~after).sum()),
        held=int(before.sum()),
    )


def _gate(report, v, p):
    incumbent = report["scores"][report["incumbent"]]
    candidate = report["search"][report["selected"]]["best"]
    reasons = []
    if incumbent["pairs"] >= 0.9 * incumbent["total"]:
        reasons.append("sufficient")
    if candidate["pairs"] <= incumbent["pairs"]:
        reasons.append("development")
    if v["gain"] < 0.02 or v["p"] > 0.05 / 8:
        reasons.append("verification")
    if not p["held"] or p["broken"]:
        reasons.append("protection")
    return dict(accepted=not reasons, verification=v, protected=p, reasons=reasons)


def _audit(t, d, v, p, base, new, report):
    _validate(t, d, v, p)
    if new.digest() != report["digest"]:
        raise ValueError("Receiver changed")

    def compare(b):
        return _compare(
            b.truth, base.predict(b.z, b.h), new.predict(b.z, b.h), b.groups
        )

    return _gate(report, compare(v), compare(p))
