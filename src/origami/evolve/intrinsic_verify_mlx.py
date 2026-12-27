"""One native generation and a fixed, right-padded internal verification batch."""

import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from .correction_mlx import Tap, batches
from .intrinsic_verify import _views, _VOCAB, _BOUND


def measure(n, plan, check=False):
    enc = [n.encode(t) for t in plan["probes"]]
    read = []
    for prefix, suffix in plan["reverse"]:
        p = n.encode(prefix)
        seq = n.encode(suffix)
        if not seq or not p:
            raise ValueError("Missing teacher-forced text")
        read.append((len(p), seq))
        enc.append(p + seq)
    lengths = [len(x) for x in enc]
    if max(lengths) > _BOUND or min(lengths) < 1:
        raise ValueError("Verification input exceeds the probe budget")
    options = [n.encode(" " + k) for pair in _VOCAB for k in pair]
    if any(len(o) != 1 for o in options) or len(set(o[0] for o in options)) != 4:
        raise ValueError("Single-token verifier options required")
    ids = mx.array([x + [0] * (max(lengths) - len(x)) for x in enc], mx.int32)
    end = mx.array(lengths) - 1
    h = n.m.embed_tokens(ids)
    mask = create_attention_mask(h)
    indices = mx.arange(16)
    opt = mx.array([r[0] for r in options], mx.int32).reshape(2, 2)
    W = n.m.embed_tokens.weight[opt]
    W = mx.repeat(W, 8, axis=0).astype(mx.float32)
    axis = W[:, 0] - W[:, 1]
    observed = []
    for i, layer in enumerate(n.m.layers, 1):
        h = layer(h, mask)
        if len(n.m.layers) - i in (6, 3, 1, 0):
            z = n.m.norm(h[indices, end[:16]]).astype(mx.float32)
            observed.append(mx.sum(z * axis, axis=-1))
    gaps = mx.stack(observed, axis=1)
    if not mx.all(mx.isfinite(gaps)).item():
        raise FloatingPointError("Nonfinite verifier")
    if check:
        # Independent full forward on the same batch, last real (non-padding)
        # token. Compare projections in FP32 with the recorded functional.
        other = n.m(ids)[indices, end[:16]].astype(mx.float32)
        if not mx.all(other == z).item():
            raise ArithmeticError("Verifier tap mismatch")
        diff = mx.sum(other * W[:, 0], axis=1) - mx.sum(other * W[:, 1], axis=1)
        if mx.max(mx.abs(diff - gaps[:, -1])).item() > 0.0002:
            raise ArithmeticError("Wrong projection")
    # Compute the token likelihoods in chunks to bound vocabulary memory.
    loc = [
        (16 + i, offset - 1 + k, t)
        for i, (offset, seq) in enumerate(read)
        for k, t in enumerate(seq)
    ]
    parts = []
    for start in range(0, len(loc), 32):
        col = loc[start : start + 32]
        r, j, t = map(lambda x: mx.array(list(x)), zip(*col))
        logits = n.project(h[r, j])
        logp = logits[mx.arange(len(col)), t] - mx.logsumexp(logits, axis=-1)
        parts.extend(logp.tolist())
    if not np.isfinite(parts).all():
        raise FloatingPointError("Invalid token likelihood")
    chunks = []
    offset = 0
    for _, seq in read:
        chunks.append(parts[offset : offset + len(seq)])
        offset += len(seq)
    return gaps.tolist(), chunks, sum(lengths), int(ids.size)


class Observer:
    def __init__(self, n, prompt, *, check=False):
        self.plan = _views(prompt)
        if self.plan is None:
            raise ValueError("Unsupported prompt")
        self.tap = Tap(n, next(batches(n, [prompt])))
        self.native = self.tap.finish(self.tap.branch([0], check=check))[0]
        self.gaps, self.likelihood, self.tokens, self.padded = measure(
            n, self.plan, check
        )

    def intervene(self, dose, *, rotate=False):
        return self.tap.finish(self.tap.branch([dose], rotate=rotate))[0]

    def record(self):
        return dict(
            native=self.native,
            gaps=self.gaps,
            likelihood=self.likelihood,
            tokens=self.tokens,
            padded=self.padded,
            prefix=self.tap.work,
            features=self.tap.x[0].tolist(),
            decode=self.tap.decode_count,
        )
