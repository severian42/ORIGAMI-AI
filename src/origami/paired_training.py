"""Opt-in MLX objective for paired, fully supervised next-token training."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .representation_training import loss_and_write

_WEIGHTS = {
    "ce": 0.0,
    "contrast": 0.08,
    "whole": 0.08,
    "orig": 0.35,
    "minus_q": 0.35,
    "minus_u": 0.35,
    "minus_s": 0.35,
    "sham": 0.35,
}


def validate_worlds(tokens, targets):
    """Check layout once before fitting. Shuffle the returned indices by row."""
    x, y = np.asarray(tokens), np.asarray(targets)
    if (
        x.ndim != 2
        or not x.shape[1]
        or y.shape != (len(x),)
        or len(x) == 0
        or len(x) % 8
    ):
        raise ValueError(
            "Expected complete eight-prompt worlds with one label per prompt"
        )
    if (
        x.dtype.kind not in "iu"
        or y.dtype.kind not in "iu"
        or np.min(x) < 0
        or np.min(y) < 0
    ):
        raise ValueError("Tokens and labels must be nonnegative integers")
    labels = y.reshape(-1, 8)
    if np.any(labels[:, 0] == labels[:, 1]) or not np.array_equal(
        labels, labels[:, [0, 1, 1, 0, 0, 1, 1, 0]]
    ):
        raise ValueError("Expected distinct A and B, ordered ABBA ABBA")
    return np.arange(len(y), dtype=np.int32).reshape(-1, 8)


@dataclass(frozen=True)
class PairedObjective:
    """Use only during training. Pass the full suffix, ending in vocabulary logits."""

    method: str = "ce"
    weight: float | None = None
    strength: float = 0.5

    def __post_init__(self):
        if self.method not in _WEIGHTS:
            raise ValueError(f"Unknown method {self.method}")
        if self.weight is None:
            object.__setattr__(self, "weight", _WEIGHTS[self.method])
        if not isfinite(self.weight) or self.weight < 0 or not 0 <= self.strength <= 1:
            raise ValueError("Use a finite nonnegative penalty and mixing in [0,1]")

    def __call__(self, hidden, targets, finish):
        """Return loss, vocabulary CE and unweighted auxiliary loss for MLX autodiff."""
        import mlx.core as mx
        import mlx.nn as nn

        if hidden.ndim != 3 or not hidden.shape[1] or targets.shape != (len(hidden),):
            raise ValueError(
                "Need [batch, length, hidden] activations and [batch] targets"
            )
        aux, write = loss_and_write(mx, hidden[:, -1], self.method, self.strength)
        if self.method in ("orig", "minus_q", "minus_s", "sham", "whole"):
            hidden = mx.concatenate([hidden[:, :-1], write[:, None]], axis=1)
        logits = finish(hidden)
        if logits.ndim != 2 or len(logits) != len(targets):
            raise ValueError(
                "finish must return one vocabulary score vector per prompt"
            )
        ce = nn.losses.cross_entropy(
            logits.astype(mx.float32), targets, reduction="mean"
        )
        return ce + self.weight * aux, ce, aux
