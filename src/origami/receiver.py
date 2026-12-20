"""G28 trainable response maps. Last-FFN adapters for the frozen 8-bit LFM3.

Imports MLX only at call sites. x holds posterior mean, row, matched column,
grand mean and source standard deviation. native holds token response profiles.
No update to base weights. Use independent optimizer states per experiment.
"""

import numpy as np


def contrasts(x):
    a, b, c, d, s = [x[:, k] for k in range(5)]
    return a, a - b, a - c, (a - b) - (c - d), s


def transform(x, v, relational):
    import mlx.core as mx

    if not relational:
        return x, v
    h = mx.stack(contrasts(x), axis=1)
    a, b, c, d = [v[:, :, k] for k in range(4)]
    t = mx.stack([a, 2.5 * (a - b), 2.5 * (a - c), 2.5 * (a - b - c + d)], axis=-1)
    return h, mx.concatenate([t, v[:, :, 4:]], axis=-1)


def initialize(kind, seed, head=True):
    import mlx.core as mx

    rng = np.random.default_rng(seed)

    def init(a, b):
        return mx.array(rng.uniform(-(a**-0.5), a**-0.5, (a, b)).astype("f"))

    p = {}
    if kind == "lora":
        for j, (a, b) in enumerate([(2048, 7680), (2048, 7680), (7680, 2048)]):
            p["a" + str(j)] = init(a, 8)
            p["b" + str(j)] = mx.zeros((8, b))
    elif kind in ("orig", "fusion"):
        p["U"] = init(5 * 2048, 19)
        p["V"] = mx.zeros((19, 2048))
    elif kind != "frozen":
        raise ValueError("unknown receiver")
    if head:
        # Identical initial parameters across all token branches.
        rng = np.random.default_rng(seed + 700)
        p["Q"] = init(31, 128)
        p["R"] = mx.zeros((128, 1))
    return p


def logits(
    m,
    p,
    x,
    native,
    ids,
    kind,
    *,
    head="vector",
    scale=1.0,
    hidden_rel=None,
    token_rel=None
):
    import mlx.core as mx
    from mlx import nn

    if hidden_rel is None:
        hidden_rel = kind == "orig"
    if token_rel is None:
        token_rel = kind == "orig"
    h, v = transform(x, native, True) if hidden_rel or token_rel else (x, native)
    if not hidden_rel:
        h = x
    if not token_rel:
        v = native
    l = m.layers[-1]
    base = x[:, 0]
    if kind in ("orig", "fusion"):
        f = h * mx.rsqrt((h * h).mean(-1, keepdims=True) + 1e-7)
        z = nn.silu(f.reshape(len(x), -1) @ p["U"]) @ p["V"]
        base = base + scale * mx.sqrt((base * base).mean(-1, keepdims=True) + 1e-7) * z
    b = base.astype(mx.bfloat16)
    y = l.ffn_norm(b)
    if kind == "lora":

        def proj(w, t, k):
            u = t.astype(mx.float32) @ p["a" + k] @ p["b" + k]
            return w(t) + (8 * scale * u).astype(t.dtype)

        ff = l.feed_forward
        z = proj(ff.w2, nn.silu(proj(ff.w1, y, "0")) * proj(ff.w3, y, "1"), "2")
    else:
        z = l.feed_forward(y)
    final = m.model.embedding_norm(b + l.post_ffn_norm(z))
    emb = m.model.embed_tokens
    if head != "off":
        # One predicted logit displacement per eligible source token. Unit diagonal
        # in the tied vocabulary Gram matrix, without assuming its rows are orthogonal.
        delta = 4 * (nn.silu(v @ p["Q"]) @ p["R"]).squeeze(-1) * v[:, :, 8]
        if head == "vector":
            e = emb(ids)
            norm = (e * e).astype(mx.float32).sum(-1)
            correction = ((delta / (norm + 1.0e-7)).astype(e.dtype)[:, None, :] @ e)[
                :, 0
            ]
            final = final + correction.astype(final.dtype)
        elif head != "pointer":
            raise ValueError("invalid word readout")
    a = emb.as_linear(final).astype(mx.float32)
    if head == "pointer":
        a = a.at[mx.arange(len(x))[:, None], ids].add(delta)
    return a
