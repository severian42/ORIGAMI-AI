"""Verified examples for a finite set of competing rules.

The caller supplies concrete trials, a second implementation and an independent
reference for the intended rule. No generated program is executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from numbers import Real
from typing import Callable, Iterable, TypeVar

import numpy as np


T = TypeVar("T")


@dataclass(frozen=True)
class Witness:
    """Index into the caller's trials and verified outcome IDs in action order."""

    index: int
    cost: float
    outcomes: tuple[int, ...]
    checked: int

    def resolve(self, observed: int) -> int | None:
        """Infer the unique action consistent with an independently observed result."""
        result = _index(observed)
        if self.outcomes.count(result) != 1:
            return None
        return self.outcomes.index(result)


def _index(x):
    if (
        not isinstance(x, (int, np.integer))
        or isinstance(x, bool)
        or not 0 <= int(x) <= 2**31 - 1
    ):
        raise ValueError("Use nonnegative 32-bit outcome IDs")
    return int(x)


def _ids(values):
    data = tuple(_index(v) for v in islice(values, 257))
    if not 2 <= len(data) <= 256:
        raise ValueError("Expected 2 to 256 nonnegative integer outcome IDs")
    return data


def find_witness(
    trials: Iterable[T],
    *,
    predict: Callable[[T], Iterable[int]],
    verify: Callable[[T], Iterable[int]],
    cost: Callable[[T], float],
    budget: int,
) -> Witness | None:
    """Return the cheapest fully separating trial within the inspected prefix.

    A pair of callbacks outputs one integer per competing rule in the same
    order. The host is responsible for their independence and input integrity.
    Each inspected trial calls both once. Break cost ties by input order.
    """
    if type(budget) is not int or not 1 <= budget <= 65536:
        raise ValueError("Use a trial budget between 1 and 65536")
    best = None
    width = None
    for i, trial in enumerate(islice(trials, budget)):
        value = cost(trial)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Expected a numeric cost")
        price = float(value)
        if not np.isfinite(price) or price < 0:
            raise ValueError("Expected a finite nonnegative cost")
        a = _ids(predict(trial))
        b = _ids(verify(trial))
        if a != b:
            raise ValueError(f"Independent checks disagree at trial {i}")
        if width is not None and width != len(a):
            raise ValueError("Action count changed")
        width = len(a)
        if len(set(a)) == width and (best is None or price < best[0]):
            best = price, i, a
    if best is None:
        return None
    return Witness(best[1], best[0], best[2], i + 1)


def consequence_loss(actions, results, outcomes, *, backend):
    """Symmetric divergence between action scores and executable results.

    Both inputs are differentiable [requests, vocabulary] logits. The integer
    grid on CPU supplies a distinct result column per action for every request.
    Keep full supervised losses, including on results outside the grid.
    """
    grid = np.asarray(outcomes)
    if (
        len(actions.shape) != 2
        or len(results.shape) != 2
        or actions.shape[0] < 1
        or actions.shape[1] < 2
        or actions.shape[0] != results.shape[0]
        or grid.shape != tuple(actions.shape)
        or grid.dtype.kind not in "iu"
        or grid.min() < 0
        or grid.max() >= results.shape[1]
        or np.any(np.diff(np.sort(grid, axis=1), axis=1) == 0)
    ):
        raise ValueError("Each request needs one distinct result index per action")
    if backend == "mlx":
        import mlx.core as mx
        import mlx.nn as nn

        idx = mx.array(grid.astype(np.int32))
        p = nn.log_softmax(actions.astype(mx.float32), axis=-1)
        q = nn.log_softmax(
            mx.take_along_axis(results, idx, axis=1).astype(mx.float32), axis=-1
        )
        return ((mx.exp(p) - mx.exp(q)) * (p - q)).sum(axis=1).mean() / 2
    if backend in ("hf", "torch"):
        import torch

        idx = torch.tensor(grid.astype(np.int64), device=results.device)
        p = actions.float().log_softmax(dim=1)
        q = results.gather(1, idx).float().log_softmax(dim=1)
        return ((p.exp() - q.exp()) * (p - q)).sum(dim=1).mean() / 2
    raise ValueError("Use mlx, hf or torch")
