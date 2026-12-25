"""Selective corrections. An optional second study with a per-source fallback."""

from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .synthesis import (
    _truth,
    _metric,
    _rank,
    _check,
    _legacy,
    _contrast,
    _solve,
    _freeze,
    _inverse,
    _seal,
    _hash,
    _pred,
)

VIEWS = ("last", "mean", "embedding")


def _features(h, view, odd, center=None):
    block = h[:, :, VIEWS.index(view)].astype(float)
    if odd:
        x = block[:, 0] - block[:, 1]
        if center is None:
            center = np.zeros(x.shape[1])
    else:
        x = block.reshape(len(block), -1)
        if center is None:
            center = x.mean(0)
    x = x - center
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8), center


@dataclass(frozen=True, eq=False)
class _Selective:
    base: object
    recipe: tuple
    params: tuple
    threshold: float

    def scores(self, h):
        mu, w, x, coef, b = self.params
        v, odd, kind, _ = self.recipe
        u, _ = _features(h, v, odd, mu)
        out = u @ w + b
        if kind == "quadratic":
            out += ((u @ x.T) ** 2) @ coef
        return out

    def choices(self, z, h):
        f = self.scores(h)
        if not np.isfinite(f).all():
            raise ArithmeticError("Invalid synthesized scores")
        best = np.partition(f, -2, axis=1)[:, -2:]
        margin = best.max(1) - best.min(1)
        raw = _pred(np.stack([f, f[:, self.base.inv]], 1))
        incumbent = self.base.predict(z, None)
        return raw, incumbent, margin

    def predict(self, z, h):
        raw, old, m = self.choices(z, h)
        return np.where((m > self.threshold)[:, None], raw, old)

    @property
    def size(self):
        return sum(p.nbytes for p in self.params)

    def fingerprint(self):
        return _seal(
            [
                self.base.fingerprint(),
                self.recipe,
                self.threshold,
                [(v.shape, _hash(v)) for v in self.params],
            ]
        )


def _fit_one(t, base, recipe, threshold=0.0):
    view, odd, kind, lam = recipe
    x, mu = _features(t.arrays()[1], view, odd)
    k = x @ x.T
    y = np.eye(len(base.inv))[np.repeat(t.y, 2)]
    poly = kind == "quadratic"
    if odd:
        # Reversal negates x. Fit odd and even target components in their respective kernels.
        even = (y + y[:, base.inv]) / 2
        target = (y - y[:, base.inv]) / 2
        b = even.mean(0)
        linear = _solve(k, target, lam)
        if poly:
            coef = _solve(k * k, even - b, lam)
    else:
        b = y.mean(0)
        linear = _solve(k + k * k if poly else k, y - b, lam)
        if poly:
            coef = linear
    w = x.T @ linear
    if not poly:
        x = coef = np.empty((0, 0))
    return _Selective(
        base, recipe, tuple(_freeze(v) for v in (mu, w, x, coef, b)), threshold
    )


def _choices(t, d, base, odd, penalties=(0.03, 0.3, 3.0)):
    tic = perf_counter()
    records = []
    truth = _truth(d, base.inv)
    for view in VIEWS:
        for kind in ("linear", "quadratic"):
            for reg in penalties:
                recipe = view, odd, kind, reg
                model = _fit_one(t, base, recipe)
                raw, old, m = model.choices(*d.arrays())
                harmed = ((old == truth) & (raw != truth)).any(1)
                # The strict comparison also abstains on ties. A floor absorbs GEMM rounding.
                threshold = float(m[harmed].max(initial=0)) + 1e-9
                routed = np.where((m > threshold)[:, None], raw, old)
                records.append(
                    dict(
                        recipe=recipe,
                        threshold=threshold,
                        always=_metric(raw, d, base.inv),
                        **_metric(routed, d, base.inv),
                    )
                )
    return dict(
        best=max(records, key=_rank), trials=records, seconds=perf_counter() - tic
    )


def _selective(train, dev, inverse, *, controls=False):
    inv = _freeze(_inverse(inverse, train.z.shape[-1]))
    _check((train, dev), inv)
    tic = perf_counter()
    base, old = _legacy(train, dev, inv)
    elapsed = perf_counter() - tic
    searches = {
        "probe": _choices(train, dev, base, False),
        "aligned": _choices(train, dev, base, True),
    }
    winner = max(searches, key=lambda k: _rank(searches[k]["best"]))
    if controls:
        searches["extra"] = _choices(train, dev, base, False, (0.003, 0.1, 1.0))
    best = searches[winner]["best"]
    new = _fit_one(train, base, best["recipe"], best["threshold"])
    if _metric(new.predict(*dev.arrays()), dev, inv)["items"] != best["items"]:
        raise ArithmeticError("Compiled receiver differs from search")
    return (
        base,
        new,
        dict(
            existing=old,
            incumbent=base.name,
            selected=winner,
            searches=searches,
            threshold=best["threshold"],
            recipe=best["recipe"],
            existing_seconds=elapsed,
            bytes=new.size,
            fingerprint=new.fingerprint(),
            collisions=_contrast(base, new, dev),
        ),
    )
