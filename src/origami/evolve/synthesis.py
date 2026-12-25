"""Small, task-specific receivers over frozen answer pairs. No model dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import math
import numpy as np

from .receiver import _METHODS, _apply, _fit, _pred, _freeze, _hash
from .mastery import _inverse
from .discovery import _name, _seal


@dataclass(frozen=True, eq=False)
class _Panel:
    keys: tuple
    y: np.ndarray
    z: np.ndarray
    h: np.ndarray

    def __post_init__(self):
        n = len(self.keys)
        y, z, h = map(np.asarray, (self.y, self.z, self.h))
        if (
            not 1 <= n <= 512
            or not all(map(_name, self.keys))
            or len(set(self.keys)) != n
        ):
            raise ValueError("Use independent named source pairs")
        if (
            z.ndim != 4
            or z.shape[:3] not in ((n, 1, 2), (n, 2, 2))
            or not 2 <= z.shape[-1] <= 32
            or h.ndim != 5
            or h.shape[:-1] != z.shape[:3] + (3,)
            or not 1 <= h.shape[-1] <= 16384
            or h.size > 48000000
        ):
            raise ValueError("Invalid score or representation shape")
        if (
            y.dtype.kind not in "iu"
            or y.shape != (n,)
            or np.any(y < 0)
            or np.any(y >= z.shape[-1])
        ):
            raise ValueError("Supply a valid answer for each source")
        for v in (z, h):
            if (
                v.dtype.kind not in "ifu"
                or not np.isfinite(v).all()
                or np.max(np.abs(v.astype(float))) > 1e9
            ):
                raise ValueError("Invalid measurements")

    def arrays(self):
        return (
            self.z.reshape(-1, *self.z.shape[2:]),
            self.h.reshape(-1, *self.h.shape[2:]),
        )


def _check(panels, inv):
    used = set()
    for i, p in enumerate(panels):
        n = len(p.keys)
        if (
            used.intersection(p.keys)
            or p.z.shape[-1] != len(inv)
            or p.h.shape[-1] != panels[0].h.shape[-1]
            or p.z.shape[1] != (2 if i < 2 else 1)
            or n < 8
            or (i == 0 and n > 256)
        ):
            raise ValueError(
                "Use disjoint panels of 8–512 pairs (at most 256 teaching pairs), two training formats and one audit format"
            )
        used.update(p.keys)


def _truth(p, inv):
    a = np.repeat(p.y, p.z.shape[1])
    return np.stack((a, inv[a]), 1)


def _metric(pred, p, inv):
    hit = (pred == _truth(p, inv)).reshape(len(p.keys), -1)
    return dict(
        items=int(hit.sum()), complete=int(hit.all(1).sum()), accuracy=float(hit.mean())
    )


def _rank(r):
    return r["items"], r["complete"]


def _legacy(train, dev, inv):
    z, _ = train.arrays()
    y = np.repeat(train.y, 2)
    table = {}
    for method in (*_METHODS, "product"):
        w = _fit(method, z.astype(float), y, inv)
        pred = _pred(_apply(method, dev.arrays()[0].astype(float), inv, w))
        table[method] = (_metric(pred, dev, inv), w)
    name = max(table, key=lambda m: _rank(table[m][0]))
    return _Reader(inv, name, table[name][1]), {m: data[0] for m, data in table.items()}


def _prior(z, base):
    # Half the observed vote. Raw and bias-corrected scores can disagree.
    r = base.predict(z, None)
    k = np.arange(len(base.inv))
    return 0.25 * ((r[:, 0, None] == k).astype(float) + (r[:, 1, None] == base.inv[k]))


def _projection(x):
    # SVD via small Gram. The mean format change is deliberately retained in D.
    d = x[::2] - x[1::2]
    lam, v = np.linalg.eigh(d @ d.T)
    keep = np.flatnonzero(lam > max(1e-12, float(lam[-1]) * 1e-6))[
        -min(8, max(1, len(d) // 8)) :
    ]
    return (v[:, keep].T @ d) / np.sqrt(lam[keep, None])


def _block(h, source):
    if source == "first":
        return h[:, 0, 0].astype(float)
    if source == "joint":
        return np.concatenate(
            [h[:, :, i].reshape(len(h), -1) for i in (0, 1)], 1
        ).astype(float)
    i = {"last": 0, "mean": 1, "embedding": 2}[source]
    return h[:, :, i].reshape(len(h), -1).astype(float)


def _design(h, source, remove, prep=None):
    x = _block(h, source)
    if prep is None:
        mu = x.mean(0)
        # One training-only RMS per channel keeps the last and pooled states comparable.
        a = (x - mu).reshape(len(h), 2 if source == "joint" else 1, -1)
        scale = np.repeat(np.maximum(1e-8, np.sqrt((a * a).mean((0, 2)))), a.shape[2])
        basis = _projection((x - mu) / scale) if remove else np.empty((0, x.shape[1]))
        prep = mu, scale, basis
    mu, scale, basis = prep
    x = (x - mu) / scale
    if len(basis):
        x -= (x @ basis.T) @ basis
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8), prep


def _kernel(k, kind):
    # For unit rows the quadratic includes main effects and all pair products.
    return k if kind == "linear" else (2 * k + k * k) / 3


@dataclass(frozen=True, eq=False)
class _Reader:
    inv: np.ndarray
    name: str
    weights: dict
    transform: tuple | None = None

    def predict(self, z, h):
        z = np.asarray(z, dtype=float)
        if self.transform is None:
            return _pred(_apply(self.name, z, self.inv, self.weights))
        source, kind, prep, reference, weight, bias, correction = self.transform
        x, _ = _design(h, source, False, prep)
        if kind == "linear":
            v = x @ weight
        else:
            v = _kernel(x @ reference.T, kind) @ weight
        v += bias
        if correction:
            v += _prior(z, _Reader(self.inv, self.name, self.weights))
        return _pred(np.stack([v, v[:, self.inv]], 1))

    def fingerprint(self):
        info = [self.inv.tolist(), self.name, self.weights]
        if self.transform is not None:
            source, kind, prep, ref, weight, bias, corr = self.transform
            info.extend(
                [
                    source,
                    kind,
                    corr,
                    [
                        (a.shape, a.dtype.str, _hash(a))
                        for a in (*prep, ref, weight, bias)
                    ],
                ]
            )
        return _seal(info)

    @property
    def size(self):
        if self.transform is None:
            return 0
        _, _, prep, ref, w, b, _ = self.transform
        return sum(a.nbytes for a in (*prep, ref, w, b))


def _target(train, base):
    z, _ = train.arrays()
    y = np.eye(len(base.inv))[np.repeat(train.y, 2)]
    t = np.hstack([y, y - _prior(z, base)])
    return t - t.mean(0), t.mean(0)


def _solve(K, y, lam):
    return np.linalg.solve(K + np.eye(len(K)) * lam, y)


def _compile(train, base, recipe):
    source, remove, kind, lam, correction = recipe
    x, prep = _design(train.arrays()[1], source, remove)
    y, bias = _target(train, base)
    dim = len(base.inv)
    pick = slice(dim, None) if correction else slice(dim)
    w = _solve(_kernel(x @ x.T, kind), y, lam)[:, pick]
    if kind == "linear":
        w = x.T @ w
        x = np.empty((0, 0))
    # Save the final transform, never all the rejected checkpoints.
    data = (
        source,
        kind,
        tuple(_freeze(a) for a in prep),
        _freeze(x),
        _freeze(w),
        _freeze(bias[pick]),
        correction,
    )
    return _Reader(base.inv, base.name, base.weights, data)


def _search(train, dev, base, remove, sources, penalties=(0.03, 0.3, 3.0)):
    start = perf_counter()
    y, bias = _target(train, base)
    inv = base.inv
    prior = _prior(dev.arrays()[0], base)
    records = []
    for source in sources:
        x, _prep = _design(train.arrays()[1], source, remove)
        t, _ = _design(dev.arrays()[1], source, remove, _prep)
        K, R = x @ x.T, t @ x.T
        for kind in ("linear", "quadratic"):
            k, r = _kernel(K, kind), _kernel(R, kind)
            for lam in penalties:
                v = r @ _solve(k, y, lam) + bias
                for corr, f in enumerate(np.split(v, 2, axis=1)):
                    if corr:
                        f = f + prior
                    pred = _pred(np.stack([f, f[:, inv]], 1))
                    records.append(
                        dict(
                            recipe=(source, remove, kind, lam, bool(corr)),
                            **_metric(pred, dev, inv),
                        )
                    )
    return dict(
        best=max(records, key=_rank), trials=records, seconds=perf_counter() - start
    )


def _paired(old, new, truth):
    a, b = old == truth, new == truth
    d = b.sum(1) - a.sum(1)
    plus, minus = int((d > 0).sum()), int((d < 0).sum())
    n = plus + minus
    p = sum(math.comb(n, i) for i in range(plus, n + 1)) / (1 << n)
    return dict(
        items=int(truth.size),
        before=int(a.sum()),
        after=int(b.sum()),
        rescued=int((~a & b).sum()),
        broken=int((a & ~b).sum()),
        wins=plus,
        losses=minus,
        p=float(p),
        gain=float(b.mean() - a.mean()),
    )


def _contrast(base, trial, dev):
    z, h = dev.arrays()
    old, new = base.predict(z, h), trial.predict(z, h)
    y = _truth(dev, base.inv)
    # Keep the labeled response profile. A collision refers only to discrete answers.
    bins = {}
    for a, b, t in zip(old, new, y):
        key = tuple(map(int, a))
        counts = bins.setdefault(key, {})
        row = counts.setdefault(int(t[0]), [0, 0, 0])
        row[0] += 1
        row[1] += int(a[0] == t[0])
        row[2] += int(b[0] == t[0])
    return [
        dict(
            output=list(k),
            targets=[
                dict(target=y, n=r[0], old_correct=r[1], new_correct=r[2])
                for y, r in sorted(v.items())
            ],
        )
        for k, v in sorted(bins.items())
        if len(v) > 1
    ]


def _select(train, dev, inverse, *, controls=False):
    inv = _freeze(_inverse(inverse, train.z.shape[-1]))
    _check((train, dev), inv)
    start = perf_counter()
    base, old = _legacy(train, dev, inv)
    elapsed = perf_counter() - start
    sources = ("first", "last", "mean", "joint")
    ordinary = _search(train, dev, base, False, sources)
    aligned = _search(train, dev, base, True, sources)
    searches = dict(probe=ordinary, aligned=aligned)
    winner = max(searches, key=lambda m: _rank(searches[m]["best"]))
    if controls:
        searches["embedding"] = _search(train, dev, base, False, ("embedding",))
    record = searches[winner]["best"]
    new = _compile(train, base, record["recipe"])
    if _metric(new.predict(*dev.arrays()), dev, inv)["items"] != record["items"]:
        raise ArithmeticError("Compiled receiver differs from search")
    report = dict(
        existing=old,
        existing_seconds=elapsed,
        incumbent=base.name,
        searches=searches,
        selected=winner,
        recipe=record["recipe"],
        bytes=new.size,
        fingerprint=new.fingerprint(),
        collisions=_contrast(base, new, dev),
    )
    return base, new, report


def _decide(train, dev, verification, protected, base, trial, report):
    _check((train, dev, verification, protected), base.inv)
    if trial.fingerprint() != report["fingerprint"]:
        raise ValueError("Receiver changed since selection")

    def compare(panel):
        a = panel.arrays()
        return _paired(base.predict(*a), trial.predict(*a), _truth(panel, base.inv))

    v, g = compare(verification), compare(protected)
    return _gate(report, v, g)


def _gate(report, v, g):
    best = report["existing"][report["incumbent"]]
    reasons = []
    if best["accuracy"] >= 0.90:
        reasons.append("already_sufficient")
    if report["searches"][report["selected"]]["best"]["items"] <= best["items"]:
        reasons.append("development")
    if v["gain"] + 1e-12 < 0.02 or v["p"] > 0.05 / 8:
        reasons.append("verification")
    if not g["before"] or g["broken"]:
        reasons.append("protection")
    return dict(accepted=not reasons, reasons=reasons, verification=v, protected=g)
