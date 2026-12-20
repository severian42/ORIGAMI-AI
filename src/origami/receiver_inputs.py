"""Offline LFM3 receiver inputs from four-by-four prefix and evidence pairings."""

import numpy as np
import re
from .language_memory import match


def words(text):
    return re.findall("[a-z]+", text.lower())


def ids_table(t, docs):
    # Fixed vocabulary from snippet tokens and single-token casing variants only.
    vocab = {}
    meta = {}
    for tid in np.unique(docs):
        token = t.decode([int(tid)])
        s = token.strip()
        vs = [int(tid)]
        if s.isalpha():
            for v in [" " + s.title(), " " + s.lower()]:
                ix = t.encode(v, add_special_tokens=False).ids
                if len(ix) == 1 and ix[0] not in vs:
                    vs.append(ix[0])
        vocab[tid] = vs
        for v in vs:
            w = t.decode([v])
            z = w.strip()
            meta[v] = [
                w.startswith(" "),
                min(len(z) / 10, 2),
                z.isalpha(),
                z.istitle(),
                z.isupper(),
                z.islower(),
                z.isnumeric(),
            ]
    return vocab, meta


def build(m, t, h, s, docs, txt, variant="joint"):
    """Return MLX-ready arrays, assignment marginals and independent probabilities.
    h is the final pre-FFN activation for each prompt. s contains pairing scores.
    docs holds 32 token IDs padded with 124893 for each snippet.
    """
    import mlx.core as mx

    if h.shape != (len(txt), 4, 4, 2048) or docs.shape != (len(txt), 4, 32):
        raise ValueError(
            "requires four LFM3 headline prefixes and four snippets per group"
        )
    vocab, meta = ids_table(t, docs)
    p = match(s)
    local = match(s, "local")
    if variant == "row":
        p = local
    elif variant == "wrong":
        p = np.roll(p, 1, axis=2)
    elif variant == "balanced":
        p = match(s, "balanced")
    elif variant != "joint":
        raise ValueError(variant)

    def prep(p):
        win = p.argmax(2)
        candidates = np.zeros((len(p), 4, 64), dtype="i")
        a = np.zeros((*candidates.shape, 31), "f")
        for g in range(len(p)):
            for i in range(4):
                j = win[g, i]
                doc = docs[g, j]
                vs = list(dict.fromkeys([int(x) for x in doc if x != 124893]))
                extra = list(
                    dict.fromkeys(z for v in vs for z in vocab[v][1:] if z not in vs)
                )
                head = words(txt[g][0][i])
                dist = np.sort(p[g, i])
                for k, v in enumerate((vs + extra)[:64]):
                    candidates[g, i, k] = v
                    w = t.decode([v]).strip().lower()
                    src = next(r for r, x in enumerate(doc) if v in vocab[x])
                    a[g, i, k, 8:] = [
                        1.0,
                        *meta[v],
                        v in vs,
                        src / 32,
                        src < 5,
                        src < 12,
                        (doc == v).sum() / 3,
                        sum(v in ds for ds in docs[g]) / 4,
                        w in head,
                        len(head) / 8,
                        dist[-1],
                        dist[-2],
                        np.sum(p[g, i] ** 2),
                        min(s[g, i, j] - s[g, i].mean(), 20) / 10,
                        min(s[g, i, j] - s[g, :, j].mean(), 20) / 10,
                        local[g, i, j],
                        len(w) > 3,
                    ]
        return candidates, a

    ids, a = prep(p)
    # The natural word basis and scores use the frozen native head on every view.
    native = []
    for i in range(0, len(h), 16):
        v = mx.array(h[i : i + 16]).astype(mx.bfloat16).reshape(-1, 2048)
        l = m.layers[-1]
        z = m.model.embedding_norm(v + l.post_ffn_norm(l.feed_forward(l.ffn_norm(v))))
        e = m.model.embed_tokens(mx.array(ids[i : i + 16])).reshape(-1, 256, 2048)
        scores = z.reshape(-1, 16, 2048) @ e.transpose(0, 2, 1)
        mx.eval(scores, e)
        native.append(
            np.asarray(scores.astype(mx.float32)).reshape(-1, 4, 4, 4, 64).copy()
        )
    scores = np.concatenate(native)
    q = np.arange(len(p))[:, None]
    i = np.arange(4)[None, :]
    j = p.argmax(2)
    best = scores[q, i, j, i]
    row = scores.mean(2)[q, i, i]
    col = scores.mean(1)[q, j, i]
    allmean = scores.mean((1, 2))
    mat = scores[q, i, :, i]
    a[..., :8] = (
        np.stack(
            [
                best,
                row,
                col,
                allmean,
                mat.max(2),
                mat.min(2),
                mat.std(2),
                scores.std((1, 2)),
            ],
            -1,
        )
        / 10
    )
    a *= a[..., 8:9]
    # Five 2048-dimensional statistics available to both coordinate systems.
    anchor = (h * p[..., None]).sum(2).astype("f")
    row = h.mean(2)
    col = h.mean(1)[q, j]
    grand = np.broadcast_to(h.mean((1, 2))[:, None], row.shape)
    std = h.std(2)
    f = np.stack([anchor, row, col, grand, std], 2)
    return dict(
        x=f.reshape(-1, 5, 2048),
        native=a.reshape(-1, 64, 31),
        ids=ids.reshape(-1, 64),
        p=p,
        local=local,
    )


def coherent(x, h, p):
    """Use the same distribution in the anchor and column reference."""
    out = x.copy()
    out[:, 2] = (p @ h.mean(axis=1)).reshape(-1, 2048)
    return out
