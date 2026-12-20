"""One pass, two depths. Optional answer-space intervention, no prompt replay."""

import numpy as np
from time import perf_counter


def corrections(early, late):
    a, b = np.asarray(early, float), np.asarray(late, float)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not 2 <= len(a) <= 8
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Invalid readings")
    centered = lambda x: x - x.mean()

    def prob(x):
        t = np.exp(x - x.max())
        return t / t.sum()

    # Remove a shared logit offset, bound the change relative to the late state.
    shift = centered(b - a)
    variation = float(abs(prob(a) - prob(b)).sum() / 2)
    scale = min(1.0, np.linalg.norm(centered(b)) / max(np.linalg.norm(shift), 1e-9))
    alpha = variation * 0.5 * scale
    return dict(
        native=b.tolist(),
        fixed=(b + 0.5 * shift).tolist(),
        feedback=(b + alpha * shift).tolist(),
        reversed=(b - alpha * shift).tolist(),
        alpha=float(alpha),
        variation=variation,
    )


def depths(e, x, at):
    """Match the two local backends' masks on a cache-free prefill."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    m = e.net.model
    h = m.embed_tokens(x)
    smol = e.kind == "smollm3"
    norm = m.norm if smol else m.embedding_norm
    full = create_attention_mask(h, None)
    for i, layer in enumerate(m.layers):
        if smol:
            mask = (
                create_attention_mask(h, None, window_size=m.sliding_window)
                if layer.use_sliding
                else full
            )
        elif layer.is_attention_layer:
            mask = (
                create_attention_mask(h, None, window_size=m.config.sliding_window)
                if layer.layer_type == "sliding_attention"
                else full
            )
        else:
            mask = create_ssm_mask(h, None)
        h = layer(h, mask, cache=None)
        if i + 1 == len(m.layers) * 3 // 4:
            early = norm(h)[at]
    return early, norm(h)[at]


def batch(e, seqs, width=None, feedback=False):
    start = perf_counter()
    mx = e.mx
    width = width or max(map(len, seqs))
    if (
        not seqs
        or any(not x or len(x) > width for x in seqs)
        or width > e.max_length
        or width * len(seqs) > 4096
    ):
        raise ValueError("Invalid or oversized batch")
    x = mx.array([s + [0] * (width - len(s)) for s in seqs])
    at = (mx.arange(len(seqs)), mx.array([len(s) - 1 for s in seqs]))
    if feedback:
        a, h = depths(e, x, at)
        hidden = mx.concatenate([a, h])
    else:
        hidden = e.net.model(x)[at]
    z = e.net.model.embed_tokens.as_linear(hidden)[:, mx.array(e.letters)].astype(
        mx.float32
    )
    e.sync(z)
    raw = np.asarray(z).astype(float)
    if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite logits")
    n = len(seqs)
    return raw[-n:], raw[:n] if feedback else None, perf_counter() - start
