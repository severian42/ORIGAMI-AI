"""System discovery and failure paths. No model download or optional dependency."""

from itertools import product
import numpy as np
import pytest
from origami.evolve import identify_system, SystemModel, GroundingTrial
from origami.evolve.system_models import _execute, _predictions
from origami.evolve.response_curves import curves


def bit(w):
    return int(next((s for s in reversed(w) if s != "keep"), "off") == "on")


S = ["on", "off", "keep"]


@pytest.fixture(scope="module")
def latch():
    m = identify_system(S, bit)
    assert m.accepted and m.verify()
    return m


def test_recovery_and_internal_record(latch):
    m = latch
    p = m.report
    assert p["model"]["dimension"] == 2
    assert p["model"]["family"] == "finite"
    assert p["calls"] == len(p["observations"]) == p["spent"]
    ops = m.operations()
    assert [ops[k]["kind"] for k in S] == ["reset", "reset", "permutation"]
    ops["on"]["targets"][0] = 0
    p["model"]["output"][0] = 1
    assert m.verify()
    words = [s for n in range(6) for s in product(S, repeat=n)]
    assert m.predict_many(words) == list(map(bit, words))
    assert len(m.predict(["on", "off"], trace=True)["states"]) == 3
    assert m.predict(["keep"] * 65)["answer"] is None
    assert m.predict_many([["off"], ["on"] * 65]) == [0, None]
    assert m.predict_many([]) == []
    with pytest.raises(ValueError):
        m.predict("on")
    with pytest.raises(ValueError):
        m.predict(["missing"])
    with pytest.raises(ValueError):
        m.predict_many([["on"] * 257])
    m2 = SystemModel(m.symbols, m.report)
    m2._record["calls"] = 0
    with pytest.raises(ValueError):
        m2.predict(["on"])


def test_cost_and_holdout():
    costs = []

    def observe(w):
        costs.append(1 + len(w) // 5 + int("off" in w))
        return bit(w)

    m = identify_system(
        S, observe, cost=lambda w: 1 + len(w) // 5 + int("off" in w), horizon=48
    )
    r = m.report
    assert m.accepted and r["spent"] == sum(costs) <= 2400
    stages = {}
    for item in r["observations"]:
        w = tuple(item["steps"])
        if item["stage"] not in ("pilot", "discovery"):
            assert w not in stages
        stages[w] = item["stage"]
    assert max(len(w) for w, n in stages.items() if n == "verification") == 48
    old = len(costs)
    failed = identify_system(S, observe, cost=lambda w: 2, budget=11)
    assert not failed.accepted and failed.report["spent"] == 10
    assert len(costs) == old + 5 and failed.predict(["on"])["answer"] is None
    assert failed.predict_many([[], ["on"]]) == [None, None]
    assert "budget" in failed.explain()
    with pytest.raises(ValueError):
        failed.ground(["new"], observe=observe, budget=100)


def test_late_counterexample():
    def late(w):
        return bit(w) ^ int(len(w) > 32)

    m = identify_system(S, late)
    assert not m.accepted and "verification" in m.report["reasons"]
    assert m.report["model"] is None


def test_input_validation():
    for kwargs in (
        {"cost": lambda w: 0},
        {"budget": 0},
        {"horizon": 300},
        {"objective": "maybe"},
        {"expand": 1},
    ):
        with pytest.raises(ValueError):
            identify_system(S, bit, **kwargs)
    for v in (float("nan"), float("inf"), "1", None, 2):
        with pytest.raises(ValueError):
            identify_system(S, lambda w: v, objective="binary")
    for a in (["a", "a"], ["a"], ["", "b"], "abc"):
        with pytest.raises(ValueError):
            identify_system(a, bit)


def test_ground_cumulative(latch):
    def sim(w):
        z = 0
        for a in w:
            if a == "toggle":
                z = 1 - z
            elif a == "clear" or a == "off":
                z = 0
            elif a == "on":
                z = 1
        return z

    first = latch.ground(["toggle"], observe=sim, budget=200)
    assert isinstance(first, GroundingTrial) and first.accepted
    second = first.model.ground(["clear"], observe=sim, budget=200)
    assert second.accepted and second.model.predict(["clear", "toggle"])["answer"] == 1
    assert second.model.predict(["toggle", "clear"])["answer"] == 0
    assert (
        second.model.report["calls"]
        == latch.report["calls"] + first.report["calls"] + second.report["calls"]
    )
    assert latch.symbols == tuple(S)
    with pytest.raises(ValueError):
        second.model.ground(["toggle"], observe=sim, budget=300)
    blocked = latch.ground(["toggle"], observe=sim, budget=1)
    assert not blocked.accepted and blocked.model is latch
    lying = latch.ground(
        ["toggle"], observe=lambda w: sim(w) ^ int(len(w) >= 5), budget=200
    )
    assert not lying.accepted and lying.model is latch
    with pytest.raises(ValueError):
        latch.ground(["a", "a"], observe=sim, budget=30)


def test_numeric_composition():
    def level(w):
        x = 0.0
        for s in w:
            x = {"a": 0.72 * x + 0.2, "b": 0.5 * x, "c": 0.3, "square": x * x}[s]
        return x

    model = identify_system(list("abc"), level)
    assert model.accepted and model.report["model"]["dimension"] == 1
    m = model.ground(["square"], observe=level, budget=500)
    assert m.accepted
    assert m.model.operations()["square"]["degree"] == 2
    words = [["a", "b", "square", "a"] * 12, ["a"] * 52, ["c", "square"], []]
    np.testing.assert_allclose(
        m.model.predict_many(words), list(map(level, words)), atol=1e-8
    )
    assert model.operations()["c"]["kind"] == "reset"
    assert m.model.predict(words[0], trace=True)["answer"] == pytest.approx(
        level(words[0])
    )


def test_noise_posterior():
    rng = np.random.default_rng(71)
    m = identify_system(S, lambda w: bit(w) ^ int(rng.random() < 0.06))
    assert 0 < m.report["noise"] < 0.32
    assert m.report["posterior_min"] > 0.5
    assert m.report["spent"] <= 2400
    if m.accepted:
        assert m.predict(["on", "keep"])["answer"] == 1


def test_curves_and_guard():
    cache = {(0,) * n: [1.0 - 0.7**n] for n in range(12)}
    cache.update({(0,) * n + (1,): [0.01 * n] for n in range(12)})
    forms = curves(2, cache)
    assert len(forms) == 4
    w = [(), (1, 0), (0, 1, 1), (1,) * 12]
    for p in forms:
        np.testing.assert_allclose(_predictions(p, w), [_execute(p, s)[0] for s in w])
    m = identify_system(
        ["a", "b"], lambda seq: sum(x == "a" for x in seq) * 0.25, expand=True
    )
    assert m.accepted and m.predict(["a", "a"])["answer"] == pytest.approx(
        0.5, abs=1e-6
    )
