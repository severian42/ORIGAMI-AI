"""Measure and teach distinctions between two requests across two presentations."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def _check(shape, answers):
    if len(shape) != 4 or shape[0] < 1 or tuple(shape[1:3]) != (2, 2) or shape[-1] < 2:
        raise ValueError("Expected scores [families, 2 requests, 2 views, actions]")
    ids = np.asarray(answers)
    if (
        ids.shape != (shape[0], 2)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= shape[-1])
        or np.any(ids[:, 0] == ids[:, 1])
    ):
        raise ValueError("Each family requires two distinct, valid action indices")
    return ids.astype(np.int64)


@dataclass(frozen=True)
class Contrast:
    """Changes in answer preference and whether the full receiver can use them."""

    margins: tuple[float, float]
    correct: int
    ties: int

    @property
    def complete(self):
        return self.correct == 4

    @property
    def separated(self):
        return min(self.margins) > 0

    @property
    def diagnosis(self):
        if self.complete:
            return "preserve"
        if self.separated:
            return "check_readout"
        if max(self.margins) > 0:
            return "check_view"
        return "check_distinction"


def contrast_profile(scores, answers) -> tuple[Contrast, ...]:
    """Return one diagnostic per family. Tied maxima never count as mastery.

    Use identical action axes across the two views. Each request must be scored
    on its own. Answers are independent references, kept away from inference.
    """
    x = np.asarray(scores, dtype=np.float64)
    y = _check(x.shape, answers)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite scores")
    gap = x[:, 0] - x[:, 1]
    idx = np.arange(len(y))
    d = (gap[idx, :, y[:, 0]] - gap[idx, :, y[:, 1]]) * 0.5
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite contrast")
    ties = (x == x.max(axis=-1, keepdims=True)).sum(axis=-1) > 1
    ok = (x.argmax(axis=-1) == y[:, :, None]) & ~ties
    return tuple(
        Contrast(tuple(map(float, g)), int(c.sum()), int(t.sum()))
        for g, c, t in zip(d, ok, ties)
    )


def contrast_loss(scores, answers, *, backend):
    """Smooth penalty for a weak or reversed contrast in either presentation.

    Supply raw action logits from MLX or PyTorch, and CPU integer references.
    This is an auxiliary term. Retain the ordinary supervised loss.
    """
    y = _check(scores.shape, answers)
    axis = np.arange(scores.shape[-1])
    signs = (y[:, 0, None] == axis).astype(np.float32) - (y[:, 1, None] == axis)
    if backend == "mlx":
        import mlx.core as mx

        z = scores.astype(mx.float32)
        d = ((z[:, 0] - z[:, 1]) * mx.array(signs)[:, None, :]).sum(axis=-1) * 0.5
        zero = mx.zeros_like(d[:, :1])
        return mx.logsumexp(
            mx.concatenate([zero, -d - math.log(2)], axis=1), axis=1
        ).mean()
    if backend in ("hf", "torch"):
        import torch

        z = scores.float()
        d = ((z[:, 0] - z[:, 1]) * z.new_tensor(signs)[:, None, :]).sum(dim=-1) * 0.5
        terms = torch.cat([torch.zeros_like(d[:, :1]), -d - math.log(2)], dim=1)
        return torch.logsumexp(terms, dim=1).mean()
    raise ValueError("Use mlx, hf or torch")


def contrast_anchor(scores, parent, *, backend, mode="common"):
    """Penalize shared shifts of action preferences from a frozen reference.

    Both tensors must use [families, 2 requests, 2 views, actions]. The common
    mode leaves equal and opposite changes unpenalized. Individual mode is an
    ordinary per-request control. Neither mode guarantees retention.
    """
    shape = scores.shape
    if (
        len(shape) != 4
        or shape[0] < 1
        or tuple(shape[1:3]) != (2, 2)
        or shape[-1] < 2
        or shape != parent.shape
    ):
        raise ValueError("Expected aligned scores [families, 2 requests, 2 views, actions]")
    if mode not in ("common", "individual"):
        raise ValueError("Use common or individual")
    if backend == "mlx":
        import mlx.core as mx

        delta = scores.astype(mx.float32) - mx.stop_gradient(parent.astype(mx.float32))
        delta = delta - delta.mean(axis=-1, keepdims=True)
        if mode == "common":
            delta = delta.mean(axis=1)
    elif backend in ("hf", "torch"):
        delta = scores.float() - parent.detach().float()
        delta = delta - delta.mean(dim=-1, keepdim=True)
        if mode == "common":
            delta = delta.mean(dim=1)
    else:
        raise ValueError("Use mlx, hf or torch")
    return (delta**2).mean()
