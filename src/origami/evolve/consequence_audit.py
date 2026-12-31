"""Check transfer after removing a teaching intervention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contrast import contrast_profile


@dataclass(frozen=True)
class Acquisition:
    """One fixed family scored before and after a proposed lesson."""

    missing: bool
    recovered_order: bool
    correct_actions: int
    correct_results: int
    lost_actions: int
    lost_results: int
    gained_actions: int
    gained_results: int

    @property
    def mastered(self):
        return self.correct_actions == 4 and self.correct_results == 2

    @property
    def acquired(self):
        return self.missing and self.mastered


def _strict(x, reference):
    unique = (x == x.max(axis=-1, keepdims=True)).sum(axis=-1) == 1
    return (x.argmax(axis=-1) == reference) & unique


def consequence_profile(
    *,
    before_actions,
    after_actions,
    before_results,
    after_results,
    answers,
    outcomes,
) -> tuple[Acquisition, ...]:
    """Grade held-out families on operation and independent result prompts.

    Action logits have shape [families, 2 requests, 2 views, actions]. Result
    logits have shape [families, 2 requests, results]. The grid of distinct
    outcome IDs is [families, actions]. Answers are [families, 2] action IDs.
    Maintain identical request IDs and class order. The host owns that alignment
    and independent evidence. A passed family gives no deployment permission.
    """
    a, b, u, v = (
        np.asarray(x, dtype=np.float64)
        for x in (before_actions, after_actions, before_results, after_results)
    )
    old = contrast_profile(a, answers)
    if b.shape != a.shape:
        raise ValueError("Before and after must score identical actions and families")
    new = contrast_profile(b, answers)
    grid = np.asarray(outcomes)
    if (
        u.ndim != 3
        or u.shape != v.shape
        or u.shape[:2] != a.shape[:2]
        or not np.isfinite(u).all()
        or not np.isfinite(v).all()
        or grid.shape != (len(a), a.shape[-1])
        or grid.dtype.kind not in "iu"
        or grid.min() < 0
        or grid.max() >= u.shape[-1]
        or np.any(np.diff(np.sort(grid, axis=1), axis=1) == 0)
    ):
        raise ValueError("Expected aligned result scores and distinct outcome IDs")
    y = np.asarray(answers, dtype=np.int64)
    expected = np.take_along_axis(grid, y, axis=1)
    prev_a, next_a = _strict(a, y[:, :, None]), _strict(b, y[:, :, None])
    prev_r, next_r = _strict(u, expected), _strict(v, expected)
    return tuple(
        Acquisition(
            missing=not first.separated,
            recovered_order=not first.separated and last.separated,
            correct_actions=last.correct,
            correct_results=int(next_r[i].sum()),
            lost_actions=int((prev_a[i] & ~next_a[i]).sum()),
            lost_results=int((prev_r[i] & ~next_r[i]).sum()),
            gained_actions=int((next_a[i] & ~prev_a[i]).sum()),
            gained_results=int((next_r[i] & ~prev_r[i]).sum()),
        )
        for i, (first, last) in enumerate(zip(old, new))
    )
