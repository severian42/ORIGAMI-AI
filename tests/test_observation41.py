"""End-to-end checks for synchronized observation discovery. NumPy only."""

from itertools import product
from random import Random

import numpy as np
import pytest

from origami.evolve import discover_observations, ObservationModel
from origami.evolve.observation_rules import _stats, _tables


A = ["step", "back"]
NAMES = dict.fromkeys("abcde", 1)


def light(w):
    return int(len(w) % 4 < 2)


def task(w):
    return len(w) % 2


def source(seed=4):
    rng = Random(seed)

    def read(w, ports):
        b, c = rng.randrange(2), rng.randrange(2)
        row = dict(a=b, b=c, c=b ^ c ^ light(w), d=rng.randrange(2), e=rng.randrange(2))
        return {x: row[x] for x in ports}

    return read


@pytest.fixture(scope="module")
def hidden():
    m = discover_observations(A, NAMES, source(), target=task)
    assert isinstance(m, ObservationModel) and m.accepted and m.verify()
    return m


def test_unsigned_boolean_partitions_and_pair_statistics():
    assert [len(_tables(k)) for k in (1, 2, 3)] == [1, 5, 109]
    reps = [[0, 0, 1], [1, 1, 1], [0, 1, 0], [1, 0, 1]]
    a, b = _stats(np.mean(reps, axis=1)[None, :, None], 3)
    within = [
        row[i] != row[j] for row in reps for i in range(3) for j in range(3) if i != j
    ]
    across = [
        x != y
        for i, row in enumerate(reps)
        for j, row2 in enumerate(reps)
        if i != j
        for x in row
        for y in row2
    ]
    assert a.item() == pytest.approx(np.mean(within))
    assert b.item() == pytest.approx(np.mean(across))


def test_triple_is_necessary_and_target_is_late(hidden):
    m = hidden
    assert m.selected == ("a", "b", "c")
    assert m.report["model"]["dimension"] == 4 and m.report["refinements"]
    assert m.operations()["step"]["kind"] == "permutation"
    assert m.report["target_calls"] == 28
    assert all(
        x["phase"] in {"readout", "audit"}
        for x in m.report["observations"]
        if x["ports"] is None
    )
    assert m.signature(dict(a=0, b=1, c=0)) == (1,)
    assert m.predict([])["signature"] == m.predict(["back"])["signature"]
    assert m.predict([])["answer"] != m.predict(["back"])["answer"]
    smaller = discover_observations(A, NAMES, source(), target=task, max_order=2)
    assert not smaller.accepted and smaller.report["target_calls"] == 0
    assert smaller.operations() == {} and smaller.signature({}) is None
    assert smaller.predict([])["answer"] is None
    assert smaller.predict_many([[], A]) == [None, None]
    assert "Abstain" in smaller.explain()


def test_label_free_and_task_switch(hidden):
    other = discover_observations(A, NAMES, source(), target=light)
    plain = discover_observations(A, NAMES, source())
    for m in (plain, other):
        assert m.accepted and m.report["rules"] == hidden.report["rules"]
        assert m.report["model"]["next"] == hidden.report["model"]["next"]
    assert plain.report["target_calls"] == 0
    words = [w for n in range(8) for w in product(A, repeat=n)]
    assert plain.predict_many(words) == [(light(w),) for w in words]
    assert other.predict_many(words) == list(map(light, words))
    assert hidden.predict_many(words) == list(map(task, words))
    assert other.report["plan"]["mean"] < hidden.report["plan"]["mean"]
    with pytest.raises(ValueError):
        plain.diagnose(source(), budget=1)


def test_unknown_start_repeats_and_billing(hidden):
    for i in range(4):
        read = source(i)
        ans = hidden.diagnose(lambda w, ids: read(("step",) * i + w, ids), budget=8)
        assert ans["answer"] == i % 2 and ans["spent"] == 8
        assert len(ans["trace"]) == 2 and all(
            x["ports"] == [0, 1, 2] for x in ans["observations"]
        )
    stopped = hidden.diagnose(source(), budget=7)
    assert stopped["answer"] is None and stopped["spent"] == 4
    assert stopped["reason"] == "observation budget"
    with pytest.raises(ValueError):
        hidden.diagnose(source(), budget=50, cost=lambda w: 2)


@pytest.mark.parametrize("count", [1, 2])
def test_small_panel_and_cost_limit(count):
    billed = []

    def obs(w, ids):
        billed.append(2 + len(ids))
        return {i: light(w) if i == "a" else 0 for i in ids}

    m = discover_observations(A, dict.fromkeys("ab"[:count], 1), obs, cost=lambda w: 2)
    assert m.accepted and m.report["spent"] == sum(billed)
    billed.clear()
    m = discover_observations(A, {"a": 1}, obs, cost=lambda w: 2, budget=10)
    assert not m.accepted and m.report["spent"] == sum(billed) == 9


def test_restore_and_verification(hidden):
    audit = hidden.audit(task, budget=20000)
    assert audit["passed"] and audit["spent"] == 65 * len(audit["observations"])
    paid = {
        tuple(x["steps"]) for x in hidden.report["observations"] if x["ports"] is None
    }
    assert not paid.intersection(tuple(x["steps"]) for x in audit["observations"])
    bad = hidden.audit(lambda w: 1 - task(w), budget=100)
    assert (
        bad["reason"] == "counterexample"
        and bad["witness"]["expected"] != bad["witness"]["actual"]
    )
    short = hidden.audit(task, budget=64)
    assert not short["passed"] and short["spent"] == 0
    assert hidden.verify() and hidden.accepted
    changed = discover_observations(
        A, NAMES, source(), target=lambda w: task(w) ^ int(len(w) > 28)
    )
    assert not changed.accepted and changed.report["model"] is None


def test_limits_tamper_and_invalid_data(hidden):
    for opts in (
        dict(max_order=4),
        dict(budget=False),
        dict(cost=lambda w: -1),
        dict(horizon=9),
        dict(target_cost=0),
    ):
        with pytest.raises(ValueError):
            discover_observations(A, NAMES, source(), **opts)
    for bad in (
        lambda w, ids: {},
        lambda w, ids: dict.fromkeys(ids, float("nan")),
        lambda w, ids: [0],
    ):
        with pytest.raises(ValueError):
            discover_observations(A, NAMES, bad)
    with pytest.raises(ValueError):
        hidden.predict(["x"])
    with pytest.raises(ValueError):
        hidden.signature({"a": 1})
    assert hidden.predict(["step"] * 65)["answer"] is None
    assert hidden.predict_many([A * 32, A * 33]) == [0, None]
    assert len(hidden.predict(A, trace=True)["states"]) == 3
    copy = ObservationModel(hidden.report)
    copy._record["model"]["task"][0] ^= 1
    with pytest.raises(ValueError):
        copy.predict([])
    rejected = discover_observations(A, {"flag": 1}, lambda w, ids: {"flag": 0})
    assert not rejected.accepted
    assert hidden.report["reasons"] == []


def test_effect_of_noise_and_uncorrelated_channels():
    rng = Random(719)

    def cb(w, ids):
        z = rng.randrange(2)
        row = dict(left=z, right=z ^ light(w) ^ int(rng.random() < 0.035))
        return {k: row[k] for k in ids}

    model = discover_observations(A, {"left": 1, "right": 1}, cb, target=task)
    assert model.accepted and model.report["vote_margin"] > 1
    assert model.predict(["step"] * 47)["answer"] == 1
    assert all(
        x["cost"] == 3 for x in model.report["observations"] if x["ports"] is not None
    )

    def separated(w, ids):
        row = dict(left=rng.randrange(2), right=rng.randrange(2) ^ light(w))
        return {k: row[k] for k in ids}

    rejected = discover_observations(A, {"left": 1, "right": 1}, separated, target=task)
    assert not rejected.accepted and rejected.report["target_calls"] == 0
