"""One-to-one natural evidence memory, with a late residual intervention for LFM3.

The caller supplies model states in [groups, unfinished texts, evidence, width]
order. All computations that choose evidence are blind to the missing words.
"""

import itertools
import re
import numpy as np

PERM = np.array(list(itertools.permutations(range(4))))
MATCH = np.eye(4)[PERM]


def softmax(x):
    z = np.exp(x - x.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def lexical(groups):
    def stems(v):
        return {
            w.rstrip("s")
            for w in re.findall("[a-z]+", v.lower())
            if len(w) >= 3
            and w not in {"and", "the", "for", "from", "this", "with", "over", "has"}
        }

    out = []
    for heads, docs in groups:
        fields = [stems(s) for s in docs]
        gram = []
        for head in heads:
            stems_h = stems(head)
            gram.append(
                [
                    sum(1 / sum(w in x for x in fields) for w in stems_h & doc)
                    for doc in fields
                ]
            )
        out.append(gram)
    return np.asarray(out, float)


def match(scores, method="joint"):
    x = np.asarray(scores, float)
    if x.ndim != 3 or x.shape[1:] != (4, 4) or not np.isfinite(x).all():
        raise ValueError("expected finite B x 4 x 4 scores")
    if method == "local":
        return softmax(x)
    if method == "balanced":
        p = softmax(x)
        for _ in range(24):
            p = p / p.sum(1, keepdims=True).clip(1e-300)
            p = p / p.sum(2, keepdims=True).clip(1e-300)
        return p
    # Remove the main effects of the unfinished text and of the candidate document.
    # This leaves every relative log likelihood of complete matchings invariant.
    z = x - x.mean(1, keepdims=True)
    z -= z.mean(2, keepdims=True)
    u = z.reshape(len(x), 16) @ MATCH.reshape(24, 16).T
    if method == "map":
        return MATCH[u.argmax(1)]
    if method == "joint":
        return (softmax(u) @ MATCH.reshape(24, 16)).reshape(x.shape)
    if method == "literal":
        # Conventional marginalization by exhaustive assignment, without centering.
        a = np.stack([x[:, np.arange(4), pi].sum(1) for pi in PERM], axis=1)
        prob = softmax(a)
        return np.stack(
            [
                np.stack([prob[:, PERM[:, i] == j].sum(1) for j in range(4)], 1)
                for i in range(4)
            ],
            1,
        )
    raise ValueError("unknown assignment method")


def weights(p, gain=1.0, hard=False):
    if hard:
        p = np.eye(4)[p.argmax(-1)]
    return (0.25 + gain * (p - 0.25)).astype(np.float32)


def combine(h, w, remove=0.0):
    """Preserve the prefix mean, optionally suppress evidence-only main effects."""
    if h.shape[:3] != w.shape or w.shape[-2:] != (4, 4):
        raise ValueError("incompatible state and evidence axes")
    z = np.einsum("bij,bij...->bi...", w, h, optimize=False)
    if remove:
        z -= remove * np.einsum("bij,bj...->bi...", w - 0.25, h.mean(1), optimize=False)
    return z


def intervene(m, h, past, p, *, gain=1.0, remove=0.0, hard=False):
    """Resume from the penultimate attention residual. Return full next-token logits."""
    import mlx.core as mx

    if not (
        len(m.layers) == 24
        and m.layers[-2].is_attention_layer
        and m.layers[-1].conv.L_cache == 7
    ):
        raise ValueError("requires the G27 LFM3 architecture")
    h = np.asarray(h, np.float32)
    past = np.asarray(past, np.float32)
    if h.ndim != 4 or past.shape != h.shape[:3] + (6, h.shape[-1]):
        raise ValueError("expected six causal history slots")
    p = np.asarray(p, float)
    if (
        p.shape != h.shape[:3]
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(-1), 1)
    ):
        raise ValueError("invalid matching probabilities")
    w = weights(p, gain, hard)
    v = combine(h, w, remove)
    # Retain a coherent convolution history from the most probable document.
    memory = past[np.arange(len(p))[:, None], np.arange(4), p.argmax(2)]
    width = h.shape[-1]
    x = mx.array(v.reshape(-1, width)).astype(mx.bfloat16)
    history = mx.array(memory.reshape(-1, 6, width)).astype(mx.bfloat16)

    def ff(layer, v):
        z = mx.broadcast_to(v[:, None], (len(v), 8, width))
        return (z + layer.post_ffn_norm(layer.feed_forward(layer.ffn_norm(z))))[:, -1]

    x = ff(m.layers[-2], x)
    z = mx.concatenate([history, x[:, None]], 1)
    l = m.layers[-1]
    x = x + l.post_operator_norm(l.conv(l.operator_norm(z)))[:, -1]
    f = ff(l, x)
    return m.model.embed_tokens.as_linear(m.model.embedding_norm(f)).astype(mx.float32)
