"""Isolated measurements from causal residual streams of the receiver itself."""

from dataclasses import dataclass
import numpy as np
from ..integrated.runtime import MLX


@dataclass(frozen=True)
class Desk:
    request: str
    first: str
    second: str

    def texts(self):
        return (self.request, self.first, self.second)

    def reverse(self):
        return Desk(self.request, self.second, self.first)


def unit(x):
    return x / np.maximum(1.0e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def similarities(v):
    # N x 3 spans x bands x hidden size. No mixing between desks, even within a batch.
    v = unit(v)
    q, a, b = v[:, 0], v[:, 1], v[:, 2]
    return np.stack([(q * a).sum(-1), (q * b).sum(-1)], axis=1)


class Native:
    """Model is frozen throughout. Lazy import of MLX keeps CPU analysis portable."""

    def __init__(self, model):
        from .packs import require_pack
        require_pack()
        self.engine = MLX(model, memory_limit="24GB", max_length=512)
        self.model = self.engine.net
        self.kind = {"smollm3": "smol", "lfm3": "lfm"}[self.engine.kind]
        self.mx = self.engine.mx
        self.encode = self.engine.encode
        self.bos = "<|begin_of_text|>" if self.kind == "smol" else "<|startoftext|>"
        self.layers = self.model.layers
        self.L = len(self.layers)
        self.depth = self.L // 3
        self.bands = (0, self.L // 6, self.L // 3, self.L // 2, self.L * 2 // 3)
        self.embed = self.model.model.embed_tokens
        self.norm = (
            self.model.model.norm
            if self.kind == "smol"
            else self.model.model.embedding_norm
        )
        self.work = dict(encoder=0, reader=0, suffix=0, emissions=0)
        self.yesno = [self.single(w) for w in (" No", " Yes")]

    def single(self, s):
        (i,) = self.encode(s)
        return i

    def through(self, x, lo, hi):
        for layer in self.layers[lo:hi]:
            x = layer(
                x, "causal" if self.kind == "smol" or layer.is_attention_layer else None
            )
        return x

    def _streams(self, strings):
        mx = self.mx
        texts = []
        for s in strings:
            if (
                not isinstance(s, str)
                or not s.strip()
                or len(s) > 1600
                or "<|" in s
                or "|>" in s
            ):
                raise ValueError("Supply a nonempty plain-language span")
            ids = self.encode(self.bos) + self.encode(s.strip()) + self.encode("\n")
            if not 3 <= len(ids) <= 160:
                raise ValueError("Use at most 158 tokens per span")
            texts.append(ids)
        order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
        out = {}
        while order:
            w = len(texts[order[-1]])
            n = min(len(order), max(1, 1536 // w), 96)
            take = order[-n:]
            del order[-n:]
            end = mx.array([len(texts[i]) - 1 for i in take])
            pos = mx.arange(w)[None, :]
            mask = ((pos > 0) & (pos < end[:, None])).astype(mx.float32)
            x = self.embed(
                mx.array([texts[i] + [0] * (w - len(texts[i])) for i in take])
            )
            rows = mx.arange(n)
            series = []
            lo = 0
            for hi in self.bands:
                x = self.through(x, lo, hi)
                h = x.astype(mx.float32)
                # Average unit token states so a single high-norm punctuation token cannot dominate.
                h = h * mx.rsqrt(mx.sum(h * h, axis=-1, keepdims=True) + 1.0e-10)
                series.extend(
                    [(h * mask[:, :, None]).sum(1), h[rows, end - 1], h[rows, end]]
                )
                lo = hi
            f = mx.stack(series, axis=1)
            self.engine.sync(f)
            self.work["encoder"] += n * w
            out.update(zip(take, np.asarray(f)))
        return np.stack([out[i] for i in range(len(strings))])

    def measure(self, desks):
        if not desks:
            raise ValueError("Need at least one desk")
        result = []
        for j in range(0, len(desks), 48):
            spans = [s for d in desks[j : j + 48] for s in d.texts()]
            v = self._streams(spans)
            result.append(similarities(v.reshape(-1, 3, *v.shape[1:])))
        scores = np.concatenate(result)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Invalid native measurement")
        return scores
