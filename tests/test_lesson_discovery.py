"""Finite investigation with a separate verification budget and no label on failure."""

from dataclasses import FrozenInstanceError
from itertools import product

import numpy as np
import pytest

from origami.evolve import LessonDecision, discover_lesson, select_lessons


P = {"a": {"tie": 1, "signal": 2}, "b": {"tie": 1, "signal": 3}}
Q = {"a": {"fresh": 7}, "b": {"fresh": 9}}


def find(**overrides):
    opts = dict(probes=P, checks=Q, observe=lambda _: 2, confirm=lambda _: 7, budget=2)
    return discover_lesson(**(opts | overrides))


def test_real_confirmation_follows_selection():
    calls = []
    a = find(observe=lambda q: calls.append(q) or 2,
             confirm=lambda q: calls.append(q) or 7)
    assert calls == ["signal", "fresh"]
    assert a == LessonDecision("verified", "a", ("signal",), "fresh", 2)
    assert a.verified
    with pytest.raises(FrozenInstanceError):
        a.rule = "b"


def test_cost_reservation_and_cheapest_distinct_check():
    q = {"a": {"extra": 3, "fresh": 7}, "b": {"extra": 9, "fresh": 0}}
    costs = dict(tie=1, signal=2, extra=9, fresh=3)
    ok = find(checks=q, costs=costs, budget=5)
    assert ok.verified and ok.spent == 5 and ok.confirmation == "fresh"
    blocked = find(checks=q, costs=costs, budget=4, observe=lambda _: pytest.fail())
    assert blocked.status == "budget_exhausted" and blocked.spent == 0


def test_insufficient_check_and_duplicate_inputs():
    no = find(checks={"a": {"new": 1}, "b": {"new": 1}}, observe=lambda _: pytest.fail())
    assert no.status == "no_check" and no.spent == 0 and no.rule is None
    with pytest.raises(ValueError, match="disjoint"):
        find(checks={"a": {"signal": 2}, "b": {"signal": 3}})


def test_requires_rejection_of_every_original_alternative():
    probes = {name: {"q": i} for i, name in enumerate("abc")}
    checks = {name: {"extra": x} for name, x in zip("abc", [1, 2, 2])}
    result = find(probes=probes, checks=checks, confirm=lambda _: pytest.fail())
    assert result.status == "no_check" and result.spent == 1
    assert result.rule is None


def test_multistep_budget_and_exhaustive_truth():
    p = {str(i): {"bit1": i % 2, "bit2": i // 2} for i in range(4)}
    q = {str(i): {"reserve": [i]} for i in range(4)}
    for n, budget in product(range(4), range(5)):
        result = find(probes=p, checks=q, observe=p[str(n)].__getitem__,
                      confirm=q[str(n)].__getitem__, budget=budget)
        assert result.verified == (budget >= 3)
        assert result.spent <= budget
        assert result.rule == (str(n) if budget >= 3 else None)
    short = find(probes=p, checks=q, budget=4, max_probes=1, observe=lambda _: 0)
    assert not short.verified and short.spent == 1


def test_check_is_frozen_before_observation():
    q = {"a": {"fresh": [1]}, "b": {"fresh": [0]}}

    def change(_):
        q["a"]["fresh"][0] = 8
        return 2

    assert find(checks=q, observe=change, confirm=lambda _: [8]).status == "disagreement"


def fail(_):
    raise LookupError()


@pytest.mark.parametrize("opts,status,spent", [
    ({"observe": fail}, "reader_error", 1),
    ({"observe": lambda _: 4}, "contradiction", 1),
    ({"observe": lambda _: 0.5}, "invalid_answer", 1),
    ({"confirm": fail}, "check_error", 2),
    ({"confirm": lambda _: 7.0}, "invalid_check", 2),
    ({"confirm": lambda _: 9}, "disagreement", 2),
    ({"budget": 0}, "budget_exhausted", 0),
])
def test_fail_closed(opts, status, spent):
    result = find(**opts)
    assert not result.verified and result.rule is None
    assert result.status == status and result.spent == spent


@pytest.mark.parametrize("opts", [
    {"budget": True}, {"budget": -2}, {"max_probes": 0}, {"max_probes": 129},
    {"checks": {"x": {"hold": 1}}}, {"costs": {}},
    {"costs": dict(tie=True, signal=1, fresh=1)}, {"checks": []},
    {"probes": {"only": {"trial": 1}}}, {"observe": None}, {"confirm": 0},
    {"checks": {"a": {"test": 1}, "b": {"other": 2}}},
])
def test_invalid_configuration_no_reads(opts):
    with pytest.raises((ValueError, TypeError)):
        find(**({"observe": lambda _: pytest.fail()} | opts))


def selection(**changes):
    a, b = find(), find(observe=lambda _: 3, confirm=lambda _: 9)
    wrong = find(confirm=lambda _: 9)
    certain = [[[2., 0.], [2., 0.]], [[0., 2.], [0., 2.]]]
    absent = [[[2., 0.], [2., 0.]], [[2., 0.], [2., 0.]]]
    return select_lessons(**(dict(
        evidence=[(a, b), (a, b), (a, b), (a, a), (b, wrong)],
        strata=["x", "y", "x", "z", "w"],
        actions=[certain, absent, absent, absent, absent],
        results=np.zeros((5, 2, 2)),
        answers=[[0, 1]] * 5,
        outcomes=[[0, 1]] * 5,
        limit=5,
    ) | changes))


def test_prioritizes_missing_avoids_duplicates_skips_rejected():
    assert selection() == (1, 2)
    assert selection(limit=1) == (1,)
    assert selection(limit=0) == ()
    assert selection(strata=["same"] * 5) == (1,)


@pytest.mark.parametrize("options", [
    {"strata": [None] * 5}, {"strata": ["x"]}, {"evidence": []},
    {"evidence": [(0, 1)] * 5}, {"limit": -1}, {"limit": True},
    {"answers": [[0, 0]] * 5}, {"outcomes": [[0, 0]] * 5},
    {"results": np.full((5, 2, 2), np.nan)},
])
def test_curation_input_errors(options):
    with pytest.raises(ValueError):
        selection(**options)
