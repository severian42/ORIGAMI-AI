"""Attenuate one fixed decision update without changing the underlying model.

All inequalities concern a specified finite panel of independently graded
responses. A successful fit says nothing about the next prompt.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
import numpy as np
from .experience import feature


@dataclass(frozen=True)
class Isolation:
    """One bounded strength function. It never uses a skill name or a partner at inference."""

    method: str
    offset: float
    direction: tuple[float, ...] = ()

    def __post_init__(self):
        if self.method not in ("scalar", "conditional", "preserve") or not isfinite(
            self.offset
        ):
            raise ValueError("Invalid isolation method or offset")
        if self.method == "conditional":
            if (
                np.ndim(self.direction) != 1
                or not 1 <= len(self.direction) <= 65536
                or np.linalg.norm(self.direction) > 1e5
                or not np.isfinite(self.direction).all()
                or abs(self.offset) > 1e5
            ):
                raise ValueError("Invalid direction")
        elif (
            self.direction
            or not 0 <= self.offset <= 1
            or (self.method == "preserve" and self.offset)
        ):
            raise ValueError("Invalid scalar attenuation")
        object.__setattr__(self, "direction", tuple(map(float, self.direction)))

    def strength(self, x):
        """Use normalized representation rows, matching the Nexus decision coordinate system."""
        x = np.asarray(x, dtype=float)
        if x.ndim < 1 or not 1 <= x.shape[-1] <= 65536 or not np.isfinite(x).all():
            raise ValueError("Invalid representation")
        if not self.direction:
            return np.full(x.shape[:-1], self.offset)
        return np.clip(x @ np.asarray(self.direction) + self.offset, 0.0, 1.0)

    def explain(self, values, weights):
        """Report the switch threshold and actual intervention, without labels."""
        x, s, _ = feature(values)
        base = float(s[1] - s[0])
        motion = float(x @ weights)
        if not np.isfinite([base, motion, base + motion]).all():
            raise ValueError("Invalid response")
        a = float(self.strength(x))
        t = -base / motion if motion else None
        return dict(
            base=base,
            proposed=base + motion,
            strength=a,
            applied=base + a * motion,
            switch=t if t is not None and 0 <= t <= 1 else None,
        )


def panel(pairs, w):
    """Strictly paired, normalized coordinates. Labels have signs -1 and +1."""
    if not 1 <= len(pairs) <= 256:
        raise ValueError("Use one to 256 repair pairs")
    w = np.asarray(w, dtype=float)
    if w.ndim != 1 or not 1 <= w.size <= 65536 or len(pairs) * w.size > 4_194_304:
        raise ValueError("Repair exceeds the bounded matrix size")
    x, b, y = [np.stack([getattr(p, k) for p in pairs]) for k in ("x", "base", "sign")]
    if (
        x.shape != (len(pairs), 2, len(w))
        or b.shape != (len(pairs), 2)
        or b.shape != y.shape
        or not np.isfinite(w).all()
        or not np.isfinite(b).all()
        or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-7, rtol=0)
        or not np.all(np.sort(y, axis=1) == [-1, 1])
    ):
        raise ValueError("Incompatible repair examples")
    x = x.reshape(-1, len(w))
    d = x @ w
    if not np.isfinite(d).all() or not np.isfinite(b.ravel() + d).all():
        raise ValueError("Nonfinite motion")
    return x, b.ravel(), y.ravel(), d


def effects(b, y, d):
    frozen = b * y > 0
    full = (b + d) * y > 0
    return ~frozen & full, frozen & ~full


def _interval(b, y, d):
    fix, harm = effects(b, y, d)
    t = np.divide(-b, d, out=np.zeros_like(d), where=fix | harm)
    lo = float(np.max(t[fix], initial=0.0))
    hi = float(np.min(t[harm], initial=1.0))
    return (
        fix,
        harm,
        t,
        dict(
            lower=lo,
            upper=hi,
            feasible=bool(lo < hi),
            lower_row=(
                int(np.flatnonzero(fix)[np.argmax(t[fix])]) if fix.any() else None
            ),
            upper_row=(
                int(np.flatnonzero(harm)[np.argmin(t[harm])]) if harm.any() else None
            ),
        ),
    )


def _dual(g, rhs):
    """Active-set nonnegative dual solve. Return KKT residuals or fail closed."""
    n = len(rhs)
    a = np.zeros(n)
    free = np.zeros(n, dtype=bool)
    for iteration in range(1, 8 * n + 33):
        residual = rhs - g @ a
        eligible = np.where(~free, residual, -np.inf)
        if eligible.max() <= 1e-9:
            err = float(
                max(0.0, residual.max(), np.max(np.abs(residual[free]), initial=0.0))
            )
            if err > 1e-7:
                return None
            return a, dict(iterations=iteration, kkt_error=err, active=int(free.sum()))
        free[int(eligible.argmax())] = True
        for _ in range(n + 1):
            z = np.zeros(n)
            try:
                z[free] = np.linalg.solve(g[np.ix_(free, free)], rhs[free])
            except np.linalg.LinAlgError:
                return None
            if not np.isfinite(z).all():
                return None
            if np.all(z[free] > 0):
                a = z
                break
            bad = free & (z <= 0)
            den = a[bad] - z[bad]
            if (den <= 0).any():
                return None
            step = (a[bad] / den).min()
            a += step * (z - a)
            drop = free & (a <= 1e-11)
            free[drop] = False
            a[drop] = 0.0
        else:
            return None
    return None


def _separator(x, indices, orientation, target, *, metric):
    # Minimize the change from alpha = 1/2. A positive semidefinite
    # term makes movement along observed within-relationship axes cheaper.
    center = x.mean(0)
    h = x[indices] - center
    u = h
    if metric != "plain":
        right = x[1::2]
        if metric == "shuffle":
            right = np.roll(right, 1, axis=0)
        diff = right - x[::2]
        diff = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-8)
        u = h + 4 * (
            (h @ diff.T)
            @ np.linalg.solve(diff @ diff.T + 0.1 * np.eye(len(diff)), diff)
        )
    gram = h @ u.T + 1.0
    g = (gram + gram.T) * 0.5 * np.outer(orientation, orientation)
    result = _dual(g, orientation * (target - 0.5))
    if result is None:
        return None
    coefficients, stats = result
    coeff = orientation * coefficients
    direction = u.T @ coeff
    offset = float(0.5 + coeff.sum() - center @ direction)
    if (
        not np.isfinite(offset)
        or abs(offset) > 1e5
        or not np.linalg.norm(direction) <= 1e5
    ):
        return None
    plan = Isolation("conditional", offset, tuple(direction))
    if np.min(orientation * (plan.strength(x[indices]) - target)) < -1e-7:
        return None
    return plan, stats


def isolate(pairs, weights, *, metric="paired", force=False):
    """Construct a local attenuation law and report its finite-panel witnesses.

    The analytic interval applies only when a positive switch is possible.
    At a threshold the decision abstains. Empty intervals require a conditional
    fit. An unresolved fit returns the frozen policy with resolved=False.
    """
    if metric not in ("plain", "paired", "shuffle"):
        raise ValueError("Unknown geometry")
    x, b, y, d = panel(pairs, weights)
    fix, harm, t, interval = _interval(b, y, d)
    details = dict(
        interval=interval,
        opportunities=int(fix.sum()),
        risks=int(harm.sum()),
        metric=metric,
        solver=None,
    )
    stop = Isolation("preserve", 0.0)
    if not fix.any():
        result = stop
    elif interval["feasible"] and not force:
        result = Isolation("scalar", 0.5 * (interval["lower"] + interval["upper"]))
    else:
        idx = np.flatnonzero(fix | harm)
        orientation = np.where(fix[idx], 1.0, -1.0)
        target = 0.8 * t[idx] + 0.2 * fix[idx]
        solved = _separator(x, idx, orientation, target, metric=metric)
        result = stop
        if solved is not None:
            result, details["solver"] = solved

    def evaluate(plan):
        hit = (b + plan.strength(x) * d) * y > 0
        return int((hit & fix).sum()), int((~hit & (b * y > 0)).sum())

    retained, lost = evaluate(result)
    resolved = retained == int(fix.sum()) and lost == 0
    if not resolved:
        result = stop
        retained, lost = evaluate(stop)
    return result, dict(
        details, method=result.method, retained=retained, losses=lost, resolved=resolved
    )
