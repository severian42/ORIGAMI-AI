"""Dense two-block Evolve adapters. Never leave trial weights attached."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import random
import numpy as np
from .engram import _finite
from .engram_memory import View, cues, join, targets


@dataclass
class Batch:
    view: View
    prefix: object = None


def combine(a, b):
    if a is None:
        return b
    view = join(a.view, b.view)
    if a.prefix is None or b.prefix is None:
        return Batch(view)
    import mlx.core as mx

    width = max(a.prefix.shape[1], b.prefix.shape[1])
    prefix = mx.concatenate(
        [
            mx.pad(v, [(0, 0), (0, width - v.shape[1]), (0, 0)])
            for v in (a.prefix, b.prefix)
        ]
    )
    mx.eval(prefix)
    return Batch(view, prefix)


def matrix(rows):
    w = max(map(len, rows))
    return np.array([list(r) + [0] * (w - len(r)) for r in rows], np.int32)


def suffix(model, h):
    from mlx_lm.models.base import create_attention_mask

    mask = create_attention_mask(h)
    for layer in model.layers[-2:]:
        h = layer(h, mask)
    return model.norm(h)


class Reader:
    def __init__(self, receiver):
        self.r = receiver
        self.n = n = receiver._net
        self.mlx = n.backend == "mlx"
        self.m = n.net.model
        if self.mlx:
            import mlx.core as mx

            if (
                getattr(self.m, "swa_idx", None) is not None
                or getattr(self.m, "pipeline_size", 1) != 1
                or not all(hasattr(layer, "self_attn") for layer in self.m.layers)
            ):
                raise ValueError("Use a dense full-attention model")
            self.head = mx.array(receiver._head)
        else:
            import torch

            self.head = torch.tensor(receiver._head, device=n.device)

    def encode(self, questions, seen=None):
        ids = self.r._tokens(questions, seen)
        if not self.mlx:
            return Batch(self.r._view(questions, ids))
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        a = matrix(ids)
        pooled = []
        last = []
        blocks = []
        with self.n._original():
            for i in range(0, len(ids), 16):
                inp = mx.array(a[i : i + 16])
                x = self.m.embed_tokens(inp)
                mask = create_attention_mask(x)
                for layer in self.m.layers[:-2]:
                    x = layer(x, mask)
                y = suffix(self.m, x).astype(mx.float32)
                lengths = mx.array([len(t) for t in ids[i : i + 16]])
                mean = (
                    y * (mx.arange(a.shape[1])[None, :] < lengths[:, None])[:, :, None]
                ).sum(1) / lengths[:, None]
                end = y[mx.arange(len(lengths)), lengths - 1]
                mx.eval(mean, end, x)
                blocks.append(x)
                pooled.append(np.array(mean, copy=True))
                last.append(np.array(end, copy=True))
        self.n.work["fit_positions"] += a.size
        view = View(
            _finite(np.vstack(pooled)),
            _finite(np.vstack(last)),
            tuple(
                cues(p, self.n.tok.encode(p, add_special_tokens=False))
                for p in questions
            ),
            tuple(tuple(x) for x in ids),
        )
        prefix = mx.concatenate(blocks)
        mx.eval(prefix)
        return Batch(view, prefix)

    def state(self):
        return self.n.fold.params if self.mlx else self.n.fold.snapshot()

    def restore(self, p):
        if self.mlx:
            self.n.fold.assign(p)
        else:
            self.n.fold.restore(p)

    @contextmanager
    def mounted(self, p):
        old = self.state()
        try:
            self.restore(p)
            yield
        finally:
            self.restore(old)

    def _forward(self, b, ix):
        pos = [len(b.view.tokens[i]) - 1 for i in ix]
        if self.mlx:
            import mlx.core as mx

            h = suffix(self.m, b.prefix[mx.array(ix)])
            h = h[mx.arange(len(ix)), mx.array(pos)].astype(mx.float32)
        else:
            import torch

            inp = torch.as_tensor(
                matrix([b.view.tokens[i] for i in ix]),
                device=self.n.device,
                dtype=torch.long,
            )
            y = self.m(input_ids=inp, use_cache=False).last_hidden_state
            h = y[
                torch.arange(len(ix), device=inp.device),
                torch.tensor(pos, device=inp.device),
            ].float()
        z = h @ self.head.T
        return z[:, 0] - z[:, 1]

    def predict(self, b, p):
        result = []
        with self.mounted(p):
            for i in range(0, len(b.view), 16):
                ix = list(range(i, min(i + 16, len(b.view))))
                if self.mlx:
                    result.append(np.array(self._forward(b, ix), copy=True))
                else:
                    import torch

                    with torch.inference_mode():
                        result.append(self._forward(b, ix).cpu().numpy().copy())
        return _finite(np.concatenate(result))

    def fit(self, train, cal, initial, seed, lr, steps):
        """Paired rehearsal with gradient clipping. Training never consumes check prompts."""
        rng = random.Random(seed)
        fold = self.n.fold
        n = len(train.view) // 2
        y = targets(2 * n)
        checkpoints = {max(1, steps // 3), max(1, 2 * steps // 3), steps}
        if self.mlx:
            import mlx.core as mx
            import mlx.nn as nn
            from .apple import _adam

            state = dict(step=0, moments={})
        else:
            import torch

            opt = torch.optim.AdamW(
                list(fold.params.values()), lr=lr, weight_decay=0.01
            )
        with self.mounted(initial):
            for t in range(1, 1 + steps):
                indices = rng.sample(range(n), min(n, 8))
                ix = [j for i in indices for j in (2 * i, 2 * i + 1)]
                rng.shuffle(ix)
                if self.mlx:
                    labels = mx.array(y[ix].astype(np.float32))

                    def loss(params):
                        fold.assign(params)
                        return nn.softplus(-labels * self._forward(train, ix)).mean()

                    p = fold.params
                    value, grad = mx.value_and_grad(loss)(p)
                    fold.assign(_adam(p, grad, state, lr))
                else:
                    opt.zero_grad(set_to_none=True)
                    z = self._forward(train, ix)
                    value = torch.nn.functional.softplus(
                        -torch.as_tensor(y[ix], device=z.device, dtype=z.dtype) * z
                    ).mean()
                    value.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(fold.params.values()), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                if t in checkpoints:
                    _finite(value.item())
                    p = self.state()
                    length = fold.relative()
                    if not np.isfinite(length) or length <= 0:
                        raise ValueError("No valid LoRA update")
                    yield p, self.predict(cal, p), dict(step=t, lr=lr, norm=length)
