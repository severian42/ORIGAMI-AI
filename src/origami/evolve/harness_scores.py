"""Optional helpers for a fixed, mutually exclusive set of answer choices."""

from __future__ import annotations

import numpy as np
from .harness import Review, Trial, _text


def best_for(review: Review, answer: str) -> Trial:
    """Choose a source for one clause by hits minus false positives, first on ties.

    Use only on aligned practice trials. This constructs a proposal. It must still
    be executed and confirmed as a whole because clauses can interfere.
    """
    _text(answer, 16384)

    def utility(trial):
        return sum(
            1 if passed else -1
            for value, passed in zip(trial.answers, trial.correct)
            if value == answer
        )

    return max(review.trials, key=utility)


def balanced_offset(anchor_logits):
    """Fit additive logit biases for an explicitly balanced calibration design.

    Columns must always identify the same actions. Apply the returned offsets
    to scores from the same model and prompt. Never fit on evaluation inputs.
    """
    z = np.asarray(anchor_logits, dtype=np.float64)
    if (
        z.ndim != 2
        or not 2 <= z.shape[1] <= 256
        or not z.shape[1] <= len(z) <= 65536
        or not np.isfinite(z).all()
        or np.max(np.abs(z)) > 300
    ):
        raise ValueError(
            "Expected a finite bounded matrix with at least one row per action"
        )
    bias = np.zeros(z.shape[1])
    for _ in range(60):
        scores = z + bias
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        bias -= np.log(p.mean(axis=0) * len(bias))
        bias -= bias.mean()
    if not np.isfinite(bias).all():
        raise ValueError("Unstable calibration")
    return bias


def strategy_shift(bare, guided) -> tuple[tuple[float, ...], float | None]:
    """Measure how much of a strategy's score change is shared across requests.

    Supply two aligned [requests, actions] matrices of raw logits. Returns the
    centered mean shift per action and its share of the squared change. A change
    that adds the same number to every action is immaterial. If there is no
    measurable relative change, the share is undefined (None). A high share
    describes a pattern in scores, not the cause of a gain in accuracy.
    """
    x = np.asarray(bare, dtype=np.float64)
    y = np.asarray(guided, dtype=np.float64)
    if (
        x.shape != y.shape
        or x.ndim != 2
        or min(x.shape) < 2
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected aligned finite logits for multiple requests and actions")
    with np.errstate(over="raise", invalid="raise"):
        try:
            diff = y - x
            diff -= diff.mean(axis=1, keepdims=True)
            shift = diff.mean(axis=0)
            scale = np.abs(diff).max()
            energy = np.square(diff / scale).mean(axis=0).sum() if scale else 0.0
            share = np.square(shift / scale).sum() / energy if energy else None
        except FloatingPointError as exc:
            raise ValueError("Unstable strategy shift") from exc
    return tuple(map(float, shift)), None if share is None else float(min(1, share))
