"""Bounded family loss using the existing Evolve receiver and optimizer."""

import math
import mlx.core as mx
import mlx.nn as nn
from .homeostasis_mlx import measures
from .apple import _adam
from .consolidation import WIDTH


def loss(logits, batch, objective, strength):
    ce = nn.losses.cross_entropy(logits, batch.y, reduction="mean")
    if objective == "ce":
        return ce
    m = measures(logits, batch)[: 2 * WIDTH].reshape(2, WIDTH, 2)
    if objective == "shuffled":
        # Exchange alternating views between families. All true labels stay intact.
        m = mx.where((mx.arange(WIDTH) % 2 == 1)[None, :, None], m[::-1], m)
    # Smooth maximum of the fork penalties over both orientations of every view.
    penalties = mx.logaddexp(0.0, 2.0 - m)
    temperature = 3.0
    robust = temperature * (
        mx.logsumexp(penalties.reshape(2, -1) / temperature, axis=-1)
        - math.log(2 * WIDTH)
    )
    return ce + strength * mx.mean(robust)


def update(n, b, params, state, lr, cfg):
    def fn(p):
        n.fold.assign(p)
        z, _ = n.suffix(b.ctx, b)
        return loss(z, b, cfg.objective, cfg.strength)

    try:
        value, grad = mx.value_and_grad(fn)(params)
        score = value.item()
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite family loss")
        new = _adam(params, grad, state, lr)
        n.work["updates"] += 1
        return new, score
    finally:
        n.fold.assign(params)
