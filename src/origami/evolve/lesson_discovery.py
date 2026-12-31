"""Choose a separating observation and earn a label on a reserved experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .investigator import Investigator, _pack


@dataclass(frozen=True)
class LessonDecision:
    """Only a confirmed decision exposes a teaching label."""

    status: str
    rule: str | None
    discovery: tuple[str, ...]
    confirmation: str | None
    spent: int

    @property
    def verified(self) -> bool:
        return self.status == "verified" and self.rule is not None


def discover_lesson(
    probes: dict,
    checks: dict,
    *,
    observe: Callable,
    confirm: Callable,
    budget: int,
    costs: dict | None = None,
    max_probes: int = 4,
) -> LessonDecision:
    """Investigate a hidden rule and check it on one fresh, discriminating input.

    The two tables map rule names to experiment IDs to predicted outcomes.
    A reserved check must distinguish the winner from every original rival.
    Callbacks receive only an experiment ID. The caller owns semantic separation
    of the inputs and the independence of the observation implementations.
    Each attempted read is charged, including failed reads.
    """
    if not callable(observe) or not callable(confirm):
        raise TypeError("Both observation sources must be callable")
    if type(probes) is not dict or type(checks) is not dict or len(probes) < 2:
        raise ValueError("Supply at least two competing rules in both tables")
    if probes.keys() != checks.keys():
        raise ValueError("Both stages must cover the same competing rules")
    if type(max_probes) is not int or not 1 <= max_probes <= 128:
        raise ValueError("Use 1 to 128 discovery probes")
    one = Investigator(probes, budget=budget, max_queries=max_probes)
    two = Investigator(checks, budget=budget, max_queries=1)
    first, second = set(next(iter(probes.values()))), set(next(iter(checks.values())))
    if first.intersection(second):
        raise ValueError("Reserve disjoint experiment IDs for confirmation")
    if costs is None:
        costs = {q: 1 for q in first | second}
    if type(costs) is not dict or costs.keys() != first | second:
        raise ValueError("Supply a cost for every experiment")
    fees = dict(costs)
    if any(type(c) is not int or not 1 <= c <= 10**9 for c in fees.values()):
        raise ValueError("Experiment costs must be positive integers up to one billion")
    # Reserve enough to confirm whichever rule wins. Skip untestable domains.
    reserved = {}
    for q in sorted(second, key=lambda key: (fees[key], key)):
        predictions = two.predictions(q)
        counts = {}
        for v in predictions.values():
            k = _pack(v)
            counts[k] = counts.get(k, 0) + 1
        for rule, v in predictions.items():
            if counts[_pack(v)] == 1:
                reserved.setdefault(rule, q)
    if not reserved:
        return LessonDecision("no_check", None, (), None, 0)
    reserve = max(fees[q] for q in reserved.values())
    if reserve > budget:
        return LessonDecision("budget_exhausted", None, (), None, 0)
    one = Investigator(
        probes,
        costs={q: fees[q] for q in first},
        budget=budget - reserve,
        max_queries=max_probes,
    ).run(observe)
    used = tuple(row["question"] for row in one.report()["trace"])
    if one.rule is None:
        return LessonDecision(one.status, None, used, None, one.spent)
    if one.rule not in reserved:
        return LessonDecision("no_check", None, used, None, one.spent)
    q = reserved[one.rule]
    spent = one.spent + fees[q]
    try:
        actual = confirm(q)
    except Exception:
        return LessonDecision("check_error", None, used, q, spent)
    try:
        matches = _pack(actual) == _pack(two.predictions(q)[one.rule])
    except (TypeError, ValueError):
        return LessonDecision("invalid_check", None, used, q, spent)
    if not matches:
        return LessonDecision("disagreement", None, used, q, spent)
    return LessonDecision("verified", one.rule, used, q, spent)
