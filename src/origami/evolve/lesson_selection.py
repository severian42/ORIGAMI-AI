"""Prioritize paired experiments the current receiver cannot yet use."""

from __future__ import annotations

import numpy as np

from .consequence_audit import consequence_profile
from .contrast import contrast_profile
from .lesson_discovery import LessonDecision


def select_lessons(
    *,
    evidence,
    strata,
    actions,
    results,
    answers,
    outcomes,
    limit: int,
) -> tuple[int, ...]:
    """Return input indices with both rules confirmed, one per stratum.

    For each family supply two LessonDecision objects, e.g. two independent
    schedules. Their rule names must differ. Keep row IDs aligned in the host.
    Inputs use the axes of consequence_profile. Use practice data only.
    Priority goes to unresolved orderings, then wrong decisions, then wrong
    results. Break ties by worst margin then input order. No automatic refit.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("Expected a nonnegative lesson count")
    a = np.asarray(actions, dtype=np.float64)
    diagnoses = contrast_profile(a, answers)
    records = consequence_profile(
        before_actions=a, after_actions=a,
        before_results=results, after_results=results,
        answers=answers, outcomes=outcomes,
    )
    if len(evidence) != len(records) or len(strata) != len(records):
        raise ValueError("Provide two observation records and one stratum per family")
    ranked = []
    for i, (pair, group, test, prior) in enumerate(
        zip(evidence, strata, records, diagnoses)
    ):
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Use nonempty string identifiers for strata")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(
            not isinstance(d, LessonDecision) for d in pair
        ):
            raise ValueError("Expected a pair of lesson decisions")
        if not all(d.verified for d in pair) or pair[0].rule == pair[1].rule:
            continue
        priority = (prior.separated, prior.correct, test.correct_results, min(prior.margins))
        ranked.append((priority, i, group))
    chosen = []
    seen = set()
    for _, i, group in sorted(ranked):
        if len(chosen) == limit:
            break
        if group not in seen:
            chosen.append(i)
            seen.add(group)
    return tuple(chosen)
