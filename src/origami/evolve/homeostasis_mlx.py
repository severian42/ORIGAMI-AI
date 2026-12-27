"""Apple MLX backend for Evolve relational homeostasis."""

from __future__ import annotations
import math
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from .apple import Fold, _adam
from .nexus_mlx import Native
from ..integrated.runtime import MLX


class Receiver(Native):
    """One unscoped Evolve fold shared across all questions."""

    def __init__(self, model, depth, rank, seed):
        self.base = MLX(model, memory_limit="16GB", max_length=512)
        if (
            self.base.kind not in ("qwen3", "smollm3")
            or not self.base.cfg.get("tie_word_embeddings")
            or "quantization" in self.base.cfg
            or any(
                t != "full_attention" for t in self.base.cfg.get("layer_types") or []
            )
        ):
            raise ValueError("Use a dense tied full-attention SmolLM3 or Qwen3")
        self.net = self.base.net
        self.m = self.net.model
        self.depth = depth
        self.cut = len(self.m.layers) - depth
        self.work = Counter()
        self.mx = mx
        self.profile = self.base.fingerprint
        self.fold = Fold(
            self.net,
            self.profile,
            SimpleNamespace(
                depth=depth,
                rank=rank,
                seed=seed,
                scoped=False,
                selective=False,
                stop="newline",
                tokens=12,
            ),
        )
        self.zero = self.fold.params
        mx.eval(self.zero)
        self.last = {k: int(k.split(".")[0]) - self.cut for k in self.zero}

    def prefix(self, ids):
        h = self.m.embed_tokens(ids)
        mask = create_attention_mask(h)
        for l in self.m.layers[: self.cut]:
            h = l(h, mask)
        self.work["prefix_positions"] += ids.size
        return h

    def suffix(self, h, batch, states=False):
        mask = create_attention_mask(h)
        track = []
        if states:
            track.append(h[batch.ix, batch.pos])
        for l in self.m.layers[self.cut :]:
            h = l(h, mask)
            if states:
                track.append(h[batch.ix, batch.pos])
        self.work["suffix_positions"] += int(h.shape[0] * h.shape[1])
        self.work["vocabulary_positions"] += len(batch.y)
        return self.project(h[batch.ix, batch.pos]), track


class Bank:
    def __init__(self, n, rows):
        self.n = n
        self.rows = rows
        self.x = []
        self.y = []
        self.fork = []
        if not rows or len(rows) % 2:
            raise ValueError("Need complete pairs")
        for r in rows:
            x = n.encode(r["prompt"])
            y = n.encode(" " + r["answer"]) + n.encode("\n")
            if (
                not x
                or not 2 <= len(y) <= 12
                or len(x) + len(y) > 256
                or n.base.eos.intersection(y)
            ):
                raise ValueError(
                    f"Unsupported prompt or response length at row {len(self.x)}"
                )
            self.x.append(x)
            self.y.append(y)
            if len(self.y) % 2 == 0:
                fork = next(
                    (j for j, (a, b) in enumerate(zip(self.y[-2], y)) if a != b), None
                )
                if fork is None:
                    raise ValueError("No distinct answer token")
                self.fork.append(fork)
        self.length = np.array([len(x) + len(y) - 1 for x, y in zip(self.x, self.y)])
        width = int(self.length.max())
        if width * len(rows) * n.base.cfg["hidden_size"] * 2 > 4 * 1024**3:
            raise MemoryError("Reduce bank width or row count")
        chunks = []
        order = np.argsort(self.length, kind="stable")
        for start in range(0, len(rows), 16):
            rr = order[start : start + 16]
            w = int(self.length[rr[-1]])
            ids = mx.array(
                [
                    self.x[i] + self.y[i][:-1] + [0] * (w - int(self.length[i]))
                    for i in rr
                ]
            )
            ctx = n.prefix(ids)
            mx.eval(ctx)
            if start == 0:
                ref = n.m(ids)
                actual = ctx
                mask = create_attention_mask(ctx)
                for l in n.m.layers[n.cut :]:
                    actual = l(actual, mask)
                err = mx.max(mx.abs(ref - n.m.norm(actual))).item()
                if err != 0:
                    raise ArithmeticError(f"Prefix identity failed {err}")
                n.work["prefix_checks"] += 1
            chunks.append(mx.pad(ctx, [(0, 0), (0, width - w), (0, 0)]))
            mx.eval(chunks[-1])
        self.h = mx.concatenate(chunks)[mx.array(np.argsort(order).astype(np.int32))]
        mx.eval(self.h)

    def batch(self, ids):
        ids = [int(i) for i in ids]
        rows = [i for k in ids for i in (2 * k, 2 * k + 1)]
        w = int(max(self.length[rows]))
        y = []
        ix = []
        pos = []
        fork = []
        starts = []
        for local, i in enumerate(rows):
            starts.append(len(y))
            fork.append(len(y) + self.fork[i // 2])
            pos.extend(range(len(self.x[i]) - 1, int(self.length[i])))
            y.extend(self.y[i])
            ix.extend([local] * len(self.y[i]))
        return SimpleNamespace(
            ctx=self.h[mx.array(rows), :w],
            ix=mx.array(ix),
            pos=mx.array(pos),
            y=mx.array(y),
            fork=mx.array(fork),
            starts=starts,
            rows=rows,
            ids=ids,
        )


def measures(z, batch):
    y = batch.y[batch.fork]
    z = z[batch.fork]
    i = mx.arange(len(y))
    return (z[i, y] - z[i, y.reshape(-1, 2)[:, ::-1].flatten()]).reshape(-1, 2)


def objective(z, batch, mode, weight):
    m = measures(z, batch)
    ce = nn.losses.cross_entropy(z, batch.y, reduction="mean")
    if mode == "shuffled":
        right = mx.concatenate([m[1:, 1], m[:1, 1]])
        m = mx.stack([m[:, 0], right], axis=1)
    signal = m.mean(1)
    offset = (m[:, 0] - m[:, 1]) * 0.5
    # Encourage a separating gap, then suppress shared decision drift only to the extent needed.
    worst = signal - mx.sqrt(offset**2 + 1e-6)
    penalty = mx.mean(
        mx.logaddexp(0.0, 2.0 - worst) + 0.25 * mx.logaddexp(0.0, 4.0 - signal)
    )
    if mode == "point":
        penalty = mx.mean(mx.logaddexp(0.0, 2.0 - m))
    return ce + weight * penalty if mode != "replay" else ce


def update(n, b, params, state, lr, mode, weight):
    def loss(p):
        n.fold.assign(p)
        z, _ = n.suffix(b.ctx, b)
        return objective(z, b, mode, weight)

    try:
        value, grad = mx.value_and_grad(loss)(params)
        candidate = _adam(params, grad, state, lr)
        score = value.item()
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite objective")
        n.work["updates"] += 1
        return candidate, score
    finally:
        n.fold.assign(params)


def metrics(n, bank, params, ids, states=False):
    """Canonical full vocabulary readout plus layerwise paired response at the decision token."""
    n.fold.assign(params)
    bits = []
    gaps = []
    pair = []
    floors = []
    lenses = []
    vectors = []
    for offset in range(0, len(ids), 8):
        b = bank.batch(ids[offset : offset + 8])
        z, layers = n.suffix(b.ctx, b, states)
        y = b.y
        v = z[mx.arange(len(y)), y]
        gap = v - mx.max(
            mx.where(mx.arange(z.shape[1])[None, :] == y[:, None], -mx.inf, z), 1
        )
        hit = mx.argmax(z, axis=1) == y
        scores = measures(z, b)
        mx.eval(gap, hit, scores)
        if not np.isfinite(np.asarray(gap)).all():
            raise FloatingPointError("Non-finite receiver")
        bits.extend(np.logical_and.reduceat(np.asarray(hit), b.starts).tolist())
        gaps.extend(np.minimum.reduceat(np.asarray(gap), b.starts).tolist())
        pair.extend(np.asarray(scores).tolist())
        floors.extend(np.asarray(gap[b.fork]).tolist())
        if states:
            labels = y[b.fork]
            V = n.m.embed_tokens.weight[labels].astype(mx.float32)
            axis = V - V.reshape(-1, 2, V.shape[1])[:, ::-1, :].reshape(V.shape)
            reps = mx.stack([n.m.norm(h[b.fork]).astype(mx.float32) for h in layers], 1)
            lenses.extend(np.asarray(mx.sum(reps * axis[:, None, :], axis=-1)).tolist())
            vectors.append(np.asarray(reps))
    info = dict(bits=bits, gaps=gaps, margin=pair, fork=floors)
    if states:
        info["lens"] = lenses
        return info, np.concatenate(vectors)
    return info
