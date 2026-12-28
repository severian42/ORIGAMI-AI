"""Anchor the effective LoRA update, independent of its choice of factors."""

from __future__ import annotations

import numpy as np


def _parts(snapshot):
    keys = {k[:-2] for k in snapshot if k.endswith(".A")}
    if not keys or set(snapshot) != {p + "." + c for p in keys for c in "AB"}:
        raise ValueError("Expected a native dense LoRA snapshot")

    def array(t):
        a = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
        if a.ndim != 2 or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("Expected finite float32 adapter factors")
        return a.astype(np.float64)

    for name in sorted(keys):
        a, b = (array(snapshot[name + "." + k]) for k in "AB")
        if (
            not a.shape[0]
            or a.shape[0] != b.shape[1]
            or min(a.shape[1], b.shape[0]) < a.shape[0]
        ):
            raise ValueError("Invalid factor dimensions")
        yield name, b, a


def _tensor(a, like):
    val = np.asarray(a, dtype=np.float32, order="C")
    if not np.isfinite(val).all():
        raise ValueError("Unrepresentable anchor")
    if hasattr(like, "detach"):
        import torch

        return torch.from_numpy(val).clone()
    return val.copy()


def _square(b, a):
    return max(0.0, float(((b.T @ b) * (a @ a.T)).sum()))


def _distance(b, a, d, c):
    return _square(np.hstack([b, -d]), np.vstack([a, c]))


def _contract(b, a, d, c, rate):
    # Best rank-r approximation of (1-rate) BA + rate DC via a tiny core.
    # Re-express in the current factor coordinates wherever they span the result.
    rank = len(a)
    l, x = np.linalg.qr(np.hstack([b * (1 - rate), d * rate]), mode="reduced")
    r, y = np.linalg.qr(np.hstack([a.T, c.T]), mode="reduced")
    u, s, v = np.linalg.svd(x @ y.T, full_matrices=False)
    left = (l @ u[:, :rank]) * s[:rank]
    right = v[:rank] @ r.T
    transform = a @ right.T
    if np.linalg.cond(transform) > 1e5:
        transform = np.eye(rank) * max(np.linalg.norm(a) / np.sqrt(rank), 1e-6)
    return np.linalg.solve(transform.T, left.T).T, transform @ right


def anchor(proposal, reference, rate):
    """Return retracted factors and pre/post Frobenius distances per decoder block.

    The effective update in both ORIGAMI backends is 2 BA. Reference and
    proposal are immutable inputs. Increasing the rank is never allowed.
    """
    if (
        type(rate) not in (int, float)
        or not 0 <= rate <= 1
        or proposal.keys() != reference.keys()
    ):
        raise ValueError("Incompatible anchor inputs")
    out = {}
    trace = {}
    for (name, b, a), (key, d, c) in zip(
        _parts(proposal), _parts(reference), strict=True
    ):
        if name != key or b.shape != d.shape or a.shape != c.shape:
            raise ValueError("Changed adapter layout")
        base = _distance(b, a, d, c)
        if rate == 1:
            new_b, new_a = d, c
        elif not rate or base <= 1e-20:
            new_b, new_a = b, a
        else:
            new_b, new_a = _contract(b, a, d, c, rate)
        # A rank constraint can prevent the desired displacement. Keep the
        # proposal if retraction increases distance, never quietly expand it.
        new_b, new_a = (x.astype(np.float32).astype(float) for x in (new_b, new_a))
        end = _distance(new_b, new_a, d, c)
        if end > base + 1e-12:
            new_b, new_a, end = b, a, base
        for k, v in (("A", new_a), ("B", new_b)):
            n = name + "." + k
            out[n] = _tensor(v, proposal[n])
        group = name.split(".")[0]
        row = trace.setdefault(group, dict(before=0.0, after=0.0))
        row["before"] += 4 * base
        row["after"] += 4 * end
    return out, {
        k: {p: float(np.sqrt(v)) for p, v in t.items()} for k, t in trace.items()
    }


def replace_block(current, previous, block):
    keys = [k for k in current if k.partition(".")[0] == block]
    if not keys or current.keys() != previous.keys():
        raise ValueError("Invalid repair block")
    return {**current, **{k: previous[k] for k in keys}}


def midpoint(previous, current):
    # The predictor follows the actual factor-space step. The anchor itself
    # operates on effective updates, not this interpolation.
    return {k: previous[k] * 0.5 + v * 0.5 for k, v in current.items()}
