"""Finite-menu inverse capability planning. No dependency on a particular network."""

import numpy as np
from itertools import combinations


def crossings(x, terms):
    """Products of specified coordinates, including the constant when requested."""
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite feature matrix")
    return np.stack([np.prod(x[:, list(s)], axis=1) for s in terms], axis=1)


def feasible_menu(loss, cost, limits, fallback=None):
    """Least cost then lowest first loss then earliest index. Smaller loss is better."""
    loss = np.asarray(loss, float)
    cost = np.asarray(cost, float)
    limits = np.asarray(limits, float)
    if (
        loss.ndim != 2
        or loss.shape != (len(cost), len(limits))
        or cost.ndim != 1
        or limits.ndim != 1
        or not len(limits)
        or not np.isfinite(loss).all()
        or not np.isfinite(limits).all()
        or not np.isfinite(cost).all()
        or (cost < 0).any()
    ):
        raise ValueError("Invalid menu")
    keep = np.flatnonzero((loss <= limits).all(1))
    if not len(keep):
        return fallback
    return int(keep[np.lexsort((keep, loss[keep, 0], cost[keep]))[0]])


def dose_plan(correlation, target, protected, grid):
    """One unit-variance signed feature. Target is required squared-loss gain.

    Protected loss increases by amplitude squared. Index -1 indicates abstention.
    Correlations must be against the current residual, with feature second moment 1.
    """
    c = np.asarray(correlation, float)
    t = np.asarray(grid, float)
    if (
        c.ndim != 1
        or not c.size
        or t.ndim != 1
        or not t.size
        or not np.isfinite(c).all()
        or not np.isfinite(t).all()
        or not np.isfinite([target, protected]).all()
        or protected < 0
        or target <= 0
        or t[0] <= 0
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Bad dose specification")
    i = int(np.argmax(abs(c)))
    good = np.flatnonzero(
        (t * t <= protected + 1.0e-12) & (2 * t * abs(c[i]) - t * t >= target - 1.0e-12)
    )
    if not len(good):
        return -1, 0, 0
    return i, int(np.sign(c[i])), int(good[0] + 1)


def factorial_surface(masks, values, width, order=2, shrink=0.0):
    """Low-order Boolean response fit. Minimum norm at zero regularization."""
    masks = np.asarray(masks)
    values = np.asarray(values, float)
    if (
        not (1 <= width <= 12 and 0 <= order <= min(4, width))
        or masks.ndim != 1
        or not len(masks)
        or len(set(masks)) != len(masks)
        or np.any((masks < 0) | (masks >= 2**width))
        or not np.issubdtype(masks.dtype, np.integer)
        or values.shape[0] != len(masks)
        or not np.isfinite(values).all()
        or not np.isfinite(shrink)
        or shrink < 0
    ):
        raise ValueError("Invalid observations")
    terms = [s for k in range(order + 1) for s in combinations(range(width), k)]
    z = 2 * ((np.arange(2**width)[:, None] >> np.arange(width)) & 1) - 1
    a = crossings(z, terms)
    v = a[masks]
    if not shrink:
        return a @ np.linalg.pinv(v) @ values
    pen = np.array([0.0 if not s else shrink * len(s) ** 2 for s in terms])
    return a @ np.linalg.solve(v.T @ v + np.diag(pen), v.T @ values)


def complement_pairs(profiles, blend=0.5):
    """Estimate the six unmeasured pair responses from both ends of a four-switch cube.

    profiles is a mapping from masks of sizes 0,1,3,4 to scalar or vector losses.
    The offset is the mean pair level implied by a quadratic surface.
    The blend combines two estimates of differences between complementary pairs.
    """
    if not (0 <= blend <= 1):
        raise ValueError("Bad mixing fraction")
    keys = [0, 1, 2, 4, 8, 14, 13, 11, 7, 15]
    p = np.array([profiles[k] for k in keys], float)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite probes")
    middle = (p[1:9].sum(0) - p[0] - p[-1]) / 6
    delta = (1 - blend) * p[1:5] - blend * p[5:9]
    delta -= delta.mean(0)
    return {
        int(2**i + 2**j): middle + delta[i] + delta[j]
        for i, j in combinations(range(4), 2)
    }
