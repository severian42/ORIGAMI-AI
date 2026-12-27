"""MLX residual binding at the decision token. All interventions are local to one forward."""

import math
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from .apple import _adam
from .homeostasis_mlx import measures


def bound(m):
    """Lower bound on the weakest of eight signed margins (per event)."""
    m = m.reshape(-1, 8)
    center = m.mean(-1)
    # Any one centered coordinate has magnitude at most sqrt(7/8) ||centered||.
    return center - mx.sqrt(0.875 * mx.sum((m - center[:, None]) ** 2, -1) + 1.0e-6)


def hidden_margins(n, b, h, shift=False):
    ids = b.fork[:16]
    t = b.y[ids]
    # Both layouts, both presentations, both directions, with identical CE in every arm.
    v = n.m.embed_tokens.weight[t].astype(mx.float32)
    axis = v - v.reshape(8, 2, -1)[:, ::-1].reshape(v.shape)
    if shift:
        axis = mx.concatenate([axis[8:], axis[:8]])
    state = n.m.norm(h[b.ix[ids], b.pos[ids]]).astype(mx.float32)
    return mx.sum(axis * state, -1)


def through(n, b, tap):
    h = b.ctx
    mask = create_attention_mask(h)
    for layer in n.m.layers[n.cut : n.cut + tap]:
        h = layer(h, mask)
    return h, mask


def tail(n, h, mask, tap):
    for layer in n.m.layers[n.cut + tap :]:
        h = layer(h, mask)
    return h


def losses(n, b, tap, mode):
    h, mask = through(n, b, tap)
    final = tail(n, h, mask, tap)
    z = n.project(final[b.ix, b.pos])
    ce = nn.losses.cross_entropy(z, b.y, reduction="mean")
    if mode.startswith("order_"):
        from .disentangle_mlx import auxiliary

        return ce, auxiliary(n, b, h, z, mode[6:])
    if mode == "ce":
        return ce, mx.array(0.0)
    if mode == "output":
        m = measures(z, b)[:8].flatten()
    else:
        m = hidden_margins(n, b, h, mode == "wrong")
    # A large worst-case penalty alone can shrink all activations. Preserve
    # the interaction first, then apply modest pressure to its weakest member.
    signal = m.reshape(-1, 4).mean(-1)
    aligned = mx.mean(mx.logaddexp(0.0, 4.0 - signal))
    if mode == "point":
        return ce, mx.mean(mx.logaddexp(0.0, 4.0 - m))
    if mode == "mean":
        return ce, aligned
    return ce, 0.85 * aligned + 0.15 * mx.mean(mx.logaddexp(0.0, 2.0 - bound(m)))


def step(n, b, p, state, cfg):
    def fn(params):
        n.fold.assign(params)
        ce, aux = losses(n, b, cfg.tap, cfg.mode)
        return ce + cfg.weight * aux

    try:
        loss, grad = mx.value_and_grad(fn)(p)
        new = _adam(p, grad, state, cfg.lr)
        score = loss.item()
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite binding loss")
        n.work["updates"] += 1
        n.work["suffix_positions"] += math.prod(b.ctx.shape[:2])
        n.work["vocabulary_positions"] += len(b.y)
        return new, score
    finally:
        n.fold.assign(p)


def diagnose(n, bank, count, tap, edits=False):
    """Unconstrained vocabulary and signed readout. Edit only the last prompt position."""
    items = []
    vectors = []
    signs = mx.array([1.0, -1.0, -1.0, 1.0])
    for i in range(0, count, 2):
        b = bank.batch(range(4 * i, 4 * min(i + 2, count)))
        ix = b.ix[b.fork]
        pos = b.pos[b.fork]
        y = b.y[b.fork]
        h, mask = through(n, b, tap)
        raw = h[ix, pos].astype(mx.float32)
        D = mx.mean(raw.reshape(-1, 4, raw.shape[-1]) * signs[None, :, None], axis=1)
        axis = n.m.embed_tokens.weight[y].astype(mx.float32)
        axis = axis - axis.reshape(-1, 2, axis.shape[-1])[:, ::-1].reshape(axis.shape)
        lens = mx.sum(n.m.norm(h[ix, pos]).astype(mx.float32) * axis, -1)
        vectors.append(np.array(D))
        changes = {"native": None}
        if edits:
            rot = mx.concatenate(
                [D[:, D.shape[1] // 2 :], -D[:, : D.shape[1] // 2]], axis=1
            )
            other = D.reshape(-1, 2, D.shape[-1])[:, ::-1].reshape(D.shape)
            changes.update(
                erase=-D,
                reverse=-2 * D,
                rotate=2 * rot,
                transplant=other - D,
                restore=None,
            )
        scores = {}
        for name, delta in changes.items():
            v = h
            if name == "restore":
                v = mx.where(
                    (mx.arange(h.shape[1])[None, :] == pos[:, None])[:, :, None],
                    h[ix, pos][:, None, :],
                    reversed_state,
                )
            if delta is not None:
                correction = (delta[:, None, :] * signs[None, :, None]).reshape(
                    raw.shape
                )
                # Gathered rows are disjoint, and contain no answer tokens at or before pos.
                v = mx.where(
                    (mx.arange(h.shape[1])[None, :] == pos[:, None])[:, :, None],
                    (raw + correction).astype(h.dtype)[:, None, :],
                    h,
                )
            if name == "reverse":
                reversed_state = v
            w = tail(n, v, mask, tap)
            z = n.project(w[ix, pos])
            gap = z[ix, y] - z[ix, y.reshape(-1, 2)[:, ::-1].flatten()]
            pred = mx.argmax(z, axis=-1)
            if not mx.isfinite(z).all().item():
                raise FloatingPointError("Nonfinite logits")
            scores[name] = dict(
                margin=gap.tolist(),
                top=pred.tolist(),
                correct=(pred == y).tolist(),
                target=z[ix, y].tolist(),
            )
            n.work["diagnostic_tail_positions"] += math.prod(h.shape[:2])
        if edits and scores["restore"] != scores["native"]:
            raise ArithmeticError("Activation restore mismatch")
        for k in range(0, len(y), 8):
            items.append(
                dict(
                    lens=lens[k : k + 8].tolist(),
                    labels=y[k : k + 8].tolist(),
                    runs={
                        tag: {a: t[k : k + 8] for a, t in rec.items()}
                        for tag, rec in scores.items()
                    },
                )
            )
    return items, np.concatenate(vectors)


def live_diagnose(n, rows, tap, *, factorial=False):
    """Repeat the prompt-only path of Native.greedy, including its exact batching and caches."""
    from collections import defaultdict
    from mlx_lm.models.cache import make_prompt_cache
    from .binding import binding_contrast

    groups = defaultdict(list)
    labels = []
    for i, r in enumerate(rows):
        tokens = n.encode(r["prompt"])
        if not 0 < len(tokens) <= 506:
            raise ValueError("Unsupported prompt length")
        groups[len(tokens)].append((i, tokens))
        labels.append(n.encode(" " + r["answer"])[0])
    batches = []
    raw = np.empty((len(rows), n.base.cfg["hidden_size"]), np.float32)
    for group in groups.values():
        for start in range(0, len(group), 24):
            part = group[start : start + 24]
            ids = mx.array([q for _, q in part])
            idx = [i for i, _ in part]
            caches = make_prompt_cache(n.net)
            h = n.m.embed_tokens(ids)
            mask = create_attention_mask(h, caches[0])
            for j, layer in enumerate(n.m.layers[: n.cut + tap]):
                h = layer(h, mask, caches[j])
            mx.eval(h)
            raw[idx] = np.asarray(h[:, -1].astype(mx.float32))
            batches.append((idx, h, ids))
            n.work["diagnostic_prefix_positions"] += ids.size
    if factorial:
        from .disentangle import _patches

        D, patches = _patches(raw)
        changes = ("native", *patches, "restore")
    else:
        D = binding_contrast(raw.reshape(-1, 4, raw.shape[-1])).astype(np.float32)
        rot = np.concatenate(
            [D[:, D.shape[1] // 2 :], -D[:, : D.shape[1] // 2]], axis=1
        )
        other = D.reshape(-1, 2, D.shape[1])[:, ::-1].reshape(D.shape)
        changes = dict(
            native=None,
            erase=-D,
            reverse=-2 * D,
            rotate=2 * rot,
            transplant=other - D,
            restore=None,
        )
        patches = {
            k: (
                dv[:, None, :] * np.array([1, -1, -1, 1], np.float32)[None, :, None]
            ).reshape(raw.shape)
            for k, dv in changes.items()
            if dv is not None
        }
    lens = np.empty(len(rows), np.float32)
    scores = {
        k: dict(
            margin=np.empty(len(rows), np.float32),
            target=np.empty(len(rows), np.float32),
            top=np.empty(len(rows), np.int32),
            correct=np.empty(len(rows), bool),
        )
        for k in changes
    }
    for idx, h, ids in batches:
        y = mx.array([labels[i] for i in idx])
        foil = mx.array([labels[i ^ 1] for i in idx])
        axis = n.m.embed_tokens.weight[y].astype(mx.float32) - n.m.embed_tokens.weight[
            foil
        ].astype(mx.float32)
        lens[idx] = np.asarray(mx.sum(n.m.norm(h[:, -1]).astype(mx.float32) * axis, -1))
        ii = mx.arange(len(idx))
        for name in changes:
            v = h
            if name == "restore":
                v = mx.concatenate([reversed_state[:, :-1], h[:, -1:]], axis=1)
            if name in patches:
                edit = mx.array(raw[idx] + patches[name][idx]).astype(h.dtype)
                v = mx.concatenate([h[:, :-1], edit[:, None, :]], axis=1)
            if name == "reverse":
                reversed_state = v
            caches = make_prompt_cache(n.net)
            mask = create_attention_mask(h, caches[0])
            for j in range(n.cut + tap, len(n.m.layers)):
                v = n.m.layers[j](v, mask, caches[j])
            z = n.m.embed_tokens.as_linear(n.m.norm(v)[:, -1]).astype(mx.float32)
            if name == "native":
                ref = n.m.embed_tokens.as_linear(
                    n.m(ids, cache=make_prompt_cache(n.net))[:, -1]
                ).astype(mx.float32)
                if not mx.all(ref == z).item():
                    raise ArithmeticError("Live logit mismatch")
                n.work["diagnostic_reference_positions"] += ids.size
            if not mx.isfinite(z).all().item():
                raise FloatingPointError("Nonfinite receiver")
            chosen = mx.argmax(z, axis=-1)
            for k, t in dict(
                margin=z[ii, y] - z[ii, foil],
                target=z[ii, y],
                top=chosen,
                correct=chosen == y,
            ).items():
                scores[name][k][idx] = np.asarray(t)
            n.work["diagnostic_tail_positions"] += ids.size
    if any(
        not np.array_equal(arr, scores["native"][k])
        for k, arr in scores["restore"].items()
    ):
        raise ArithmeticError("Restoration mismatch")
    return [
        dict(
            lens=lens[i : i + 8].tolist(),
            labels=labels[i : i + 8],
            runs={
                tag: {k: a[i : i + 8].tolist() for k, a in r.items()}
                for tag, r in scores.items()
            },
        )
        for i in range(0, len(labels), 8)
    ], D
