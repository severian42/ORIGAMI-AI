"""Inverse response reconstruction for frozen LFM3. Optional, no base weight changes."""

import numpy as np


def inverse_operator(gram, valid, ridge=0.08):
    """Ridge inverse of a normalized response dictionary, zeroing padded slots."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("positive regularization required")
    if gram.shape != (*valid.shape, valid.shape[-1]):
        raise ValueError("wrong Gram dimensions")
    a = gram * valid[:, None, :] * valid[:, :, None]
    return (
        np.linalg.inv(a + ridge * np.eye(a.shape[-1], dtype="f"))
        * valid[:, None, :]
        * valid[:, :, None]
    )


def dictionary(m, ids, valid):
    import mlx.core as mx

    e = m.model.embed_tokens(ids).astype(mx.float32)
    norm = mx.sqrt((e * e).sum(-1) + 1.0e-10)
    return e * (valid / norm)[:, :, None], norm


def initialize(seed):
    from .receiver import initialize as init
    import mlx.core as mx

    p = init("fusion", seed, False)
    rng = np.random.default_rng(seed + 700)
    p["Q"] = mx.array(rng.uniform(-(40**-0.5), 40**-0.5, (40, 128)).astype("f"))
    p["R"] = mx.zeros((128, 1))
    return p


def reconstruct(
    m,
    p,
    x,
    v,
    ids,
    operator,
    *,
    relational=True,
    inverse=True,
    gain=1.0,
    mute=False,
    swap=False
):
    """Return transformed state, reference state, desired and realized responses."""
    import mlx.core as mx
    from mlx import nn
    from .receiver import transform

    u, w = transform(x, v, relational)
    f = u * mx.rsqrt((u * u).mean(-1, keepdims=True) + 1.0e-7)
    a = x[:, 0]
    proposal = nn.silu(f.reshape(len(x), -1) @ p["U"]) @ p["V"]
    a = a + mx.sqrt((a * a).mean(-1, keepdims=True) + 1.0e-7) * proposal
    b = a.astype(mx.bfloat16)
    l = m.layers[-1]
    prior = m.model.embedding_norm(b + l.post_ffn_norm(l.feed_forward(l.ffn_norm(b))))
    mask = v[:, :, 8]
    U, norm = dictionary(m, ids, mask)
    # Each slot predicts a displacement in normalized embedding coordinates.
    target = gain * 4 * (nn.silu(w @ p["Q"]) @ p["R"]).squeeze(-1) * mask / norm
    target = mx.where(mask > 0, target, 0.0)
    if swap:
        target = mx.roll(target, 1, axis=0) * mask
    beta = (operator @ target[:, :, None]).squeeze(2) if inverse else target
    displacement = (beta[:, None, :] @ U).squeeze(1)
    final = (
        prior if mute else (prior.astype(mx.float32) + displacement).astype(prior.dtype)
    )
    observed = (
        U @ (final.astype(mx.float32) - prior.astype(mx.float32))[:, :, None]
    ).squeeze(-1)
    return final, prior, target, observed


def decode(m, state):
    import mlx.core as mx

    return m.model.embed_tokens.as_linear(state).astype(mx.float32)
