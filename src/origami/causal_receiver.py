"""Training-only interventions for a frozen producer and a trainable receiver.

One world has two views and two crossed binary factors per view, in ABBA order.
A label check does not establish the semantics of a proposed counterfactual.
"""

import numpy as np


def validate(labels):
    y = np.asarray(labels)
    if not y.size or y.ndim != 1 or len(y) % 8:
        raise ValueError("Expected complete paired quartets")
    r = y.reshape(-1, 8)
    if np.any(r[:, 0] == r[:, 1]) or not np.array_equal(
        r, r[:, [0, 1, 1, 0, 0, 1, 1, 0]]
    ):
        raise ValueError("Expected ABBA ABBA")
    return r


def centroid_reference(hidden, labels):
    """Independent label-only class transport, no factorial order required."""
    x = np.asarray(hidden, dtype=np.float64)
    y = np.asarray(labels)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) % 4:
        raise ValueError("Need quartets")
    out = x.copy()
    for j in range(0, len(x), 4):
        block = x[j : j + 4]
        ids = y[j : j + 4]
        if len(np.unique(ids)) != 2:
            raise ValueError("Need two classes")
        for i, v in enumerate(ids):
            out[j + i] += block[ids != v].mean(0) - block[ids == v].mean(0)
    return out


def component(xp, last):
    """Signed query-by-assignment component of each final position."""
    z = last.astype(xp.float32).reshape(-1, 2, 4, last.shape[-1])
    u = ((z[:, :, 0] - z[:, :, 1]) + (z[:, :, 3] - z[:, :, 2])) * 0.25
    return (
        u[:, :, None] * xp.array([1.0, -1.0, -1.0, 1.0])[None, None, :, None]
    ).reshape(last.shape)


def displacement(xp, last, kind):
    """Return a delta in float32. The rotated control matches per-row edit lengths."""
    x = last.astype(xp.float32)
    d = -2 * component(xp, x)
    if kind == "orig":
        return d
    if kind == "rotated":
        return xp.roll(d, 719, axis=1)
    z = d.reshape(-1, 2, 4, x.shape[-1])
    if kind == "pooled":
        return xp.broadcast_to(z.mean(1, keepdims=True), z.shape).reshape(x.shape)
    if kind == "swapped":
        return z[:, ::-1].reshape(x.shape)
    if kind == "donor":
        # Replace by an opposite-class example from the same presentation.
        return (
            x.reshape(-1, 4, x.shape[-1])[:, xp.array([1, 0, 3, 2])].reshape(x.shape)
            - x
        )
    if kind == "sham":
        # Keep class identities, break which rows belong to which presentation.
        idx = xp.array([0, 1, 6, 7, 4, 5, 2, 3])
        v = x.reshape(-1, 8, x.shape[-1])[:, idx].reshape(x.shape)
        return (
            (-2 * component(xp, v)).reshape(-1, 8, x.shape[-1])[:, idx].reshape(x.shape)
        )
    raise ValueError(kind)


def update_inputs(xp, h, y, kind, portion, phase):
    """One eight-prompt batch. Replace two or four examples, balanced over classes."""
    if len(h) != 8 or h.ndim != 3 or y.shape != (8,) or portion not in (2, 4):
        raise ValueError("Need one world and a dose of two or four")
    start = 4 * (phase % 2) + (2 * ((phase // 2) % 2) if portion == 2 else 0)
    mask = (xp.arange(8) >= start) & (xp.arange(8) < start + portion)
    delta = displacement(xp, h[:, -1], kind)
    last = h[:, -1].astype(xp.float32) + delta * mask[:, None]
    x = xp.concatenate([h[:, :-1], last[:, None].astype(h.dtype)], 1)
    return x, xp.where(mask, y[xp.array([1, 0, 3, 2, 5, 4, 7, 6])], y)
