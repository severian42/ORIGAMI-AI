"""Head + conditional-tail sketch on a fixed readout, for repeated contexts."""

import math
import mlx.core as mx


def sketch(h0, W, k=64, samples=128):
    """Inputs FP32. Draw ID-order midpoints, retaining repeats. No labels."""
    V, D = W.shape
    if not (0 < k < V and samples > 0 and h0.shape[-1] == D):
        raise ValueError
    z = h0 @ W.T
    ids = mx.argpartition(-z, kth=k - 1, axis=1)[:, :k]
    head = mx.take_along_axis(z, ids, axis=1)
    mask = mx.put_along_axis(z, ids, mx.array(-float("inf")), axis=1)
    tail = mx.logsumexp(mask, axis=1, keepdims=True)
    p = mx.softmax(mask, axis=1, precise=True)
    mu = p @ W
    cum = mx.cumsum(p, axis=1)
    levels = (
        (mx.arange(samples, dtype=mx.float32) + 0.5)[None, :] / samples * cum[:, -1:]
    )
    lo = mx.zeros(levels.shape, dtype=mx.int32)
    hi = lo + V - 1
    for i in range((V - 1).bit_length()):
        mid = (lo + hi) // 2
        less = mx.take_along_axis(cum, mid, axis=1) < levels
        lo = mx.where(less, mid + 1, lo)
        hi = mx.where(less, hi, mid)
    sample_mean = W[lo].mean(1)
    return dict(
        h0=h0, ids=ids, head=head, tail=tail, mu=mu, draw=lo, offset=mu - sample_mean
    )


def readout(h, W, s, target, kind):
    """Exact target dot product and top-token search restricted to the anchor head."""
    d = h - s["h0"]
    ids = s["ids"]
    if kind == "mean":
        head = s["head"] + (W[ids] @ d[:, :, None]).squeeze(-1)
        tail = s["tail"] + (s["mu"] * d).sum(-1, keepdims=True)
    elif kind in ("corrected", "raw"):
        both = mx.concatenate([ids, s["draw"]], axis=1)
        move = (W[both] @ d[:, :, None]).squeeze(-1)
        head = s["head"] + move[:, : ids.shape[1]]
        tail = move[:, ids.shape[1] :] + (s["tail"] - math.log(s["draw"].shape[1]))
        if kind == "corrected":
            tail = tail + (s["offset"] * d).sum(-1, keepdims=True)
    else:
        raise ValueError(kind)
    partition = mx.logsumexp(mx.concatenate([head, tail], axis=1), axis=1)
    pred = mx.take_along_axis(ids, head.argmax(1, keepdims=True), axis=1)[:, 0]
    return partition - (target * h).sum(1), pred
