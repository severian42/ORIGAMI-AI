"""Symmetric, question-independent measurements for two language spans."""

import re
import numpy as np
from .native import unit


def surface(a, b):
    def grams(s):
        w = re.findall(r"\w+", s.casefold())
        t = " ".join(w)
        return (
            set(w),
            set(zip(w, w[1:])),
            set(t[i : i + 3] for i in range(len(t) - 2)),
            set(re.findall(r"\d+", t)),
        )

    v = []
    for x, y in zip(grams(a), grams(b)):
        i = len(x & y)
        v.extend(
            [
                2 * i / max(1, len(x) + len(y)),
                min(len(x), len(y)) / max(1, len(x), len(y)),
            ]
        )
    return v


def measure_pairs(r, pairs):
    """Causal streams remain isolated. All cross-span operations are symmetric."""
    if not pairs or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in pairs):
        raise ValueError("Expected one or more sentence pairs")
    rows = []
    for i in range(0, len(pairs), 96):
        batch = pairs[i : i + 96]
        v = r._streams([s for p in batch for s in p]).astype("f")
        a, b = unit(v[::2]), unit(v[1::2])
        # Cross-depth alignment supplements 15 same-band readings.
        z = (a * b).sum(2)
        cross = ((a[:, :-3] * b[:, 3:]).sum(2) + (b[:, :-3] * a[:, 3:]).sum(2)) * 0.5
        rows.append(np.concatenate([z, cross, [surface(*p) for p in batch]], 1))
    f = np.concatenate(rows)
    if f.shape != (len(pairs), 35) or not np.isfinite(f).all():
        raise ArithmeticError("Invalid native pair measurements")
    return f


def profile_targets(y, bins=16):
    """Threshold response averaged over each interval. The mean is exactly y."""
    a = np.asarray(y, dtype=float)
    if (
        a.ndim != 1
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a > 1).any()
        or bins < 1
    ):
        raise ValueError("Invalid ratings or number of thresholds")
    return np.clip(a[:, None] * bins - np.arange(bins), 0, 1)


def monotone(raw):
    """Euclidean projection on bounded non-increasing response profiles."""
    if raw.ndim != 2 or raw.shape[1] == 0 or not np.isfinite(raw).all():
        raise ValueError("Expected finite threshold responses")
    out = np.empty_like(raw, dtype=float)
    for dest, row in zip(out, raw):
        stack = []
        for x in row:
            stack.append((x, 1))
            while len(stack) > 1 and stack[-2][0] < stack[-1][0]:
                a, i = stack.pop()
                b, j = stack.pop()
                stack.append(((a * i + b * j) / (i + j), i + j))
        dest[:] = [v for v, n in stack for _ in range(n)]
    return np.clip(out, 0, 1)


def transform(x, kind):
    if kind == "linear":
        return x
    if kind == "angular":
        return np.c_[np.arccos(np.clip(x[:, :15], -1, 1)), x[:, 15:]]
    if kind == "shape":
        return np.c_[x, np.sqrt(np.maximum(0, 1 - x)), x**2]
    if kind == "quadratic":
        i, j = np.triu_indices(x.shape[1])
        return np.c_[x, x[:, i] * x[:, j]]
    raise ValueError("Unknown design")


def reconstruct(x, model):
    """Return a scalar and its fitted response profile for each pair."""
    design = transform(x, model["kind"])
    raw = ((design - model["mean"]) / model["scale"]) @ model["weights"] + model["bias"]
    p = monotone(raw)
    return p.mean(1), p
