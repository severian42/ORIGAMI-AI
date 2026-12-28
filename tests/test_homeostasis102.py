"""Effective-update geometry, sign forecasts, paired memory and both safety decisions."""

from __future__ import annotations
from types import SimpleNamespace
import numpy as np
import pytest

from origami.unified import delta, forecast
from origami.unified.homeostasis import Homeostasis
from origami.unified.sequence_memory import SequenceTable, combine, calibrate
from origami.evolve.engram_memory import View, cues


def sample(seed=1):
    g = np.random.default_rng(seed)
    return {
        f"1.v.{k}": g.normal(size=shape).astype(np.float32)
        for k, shape in [("A", (2, 8)), ("B", (5, 2))]
    }


def effective(w):
    return w["1.v.B"] @ w["1.v.A"]


def test_factor_gauge_and_rank():
    x, y = sample(), sample(7)
    mixed = 0.8 * effective(x) + 0.2 * effective(y)
    u, s, v = np.linalg.svd(mixed, full_matrices=False)
    expected = (u[:, :2] * s[:2]) @ v[:2]
    after, report = delta.anchor(x, y, 0.2)
    np.testing.assert_allclose(effective(after), expected, atol=2e-6)
    assert report["1"]["after"] < report["1"]["before"]
    assert report["1"]["before"] == pytest.approx(
        2 * np.linalg.norm(effective(x) - effective(y))
    )
    gauge = np.array([[1.0, -2.0], [0.0, 1.0]], np.float32)
    z = {"1.v.A": gauge @ x["1.v.A"], "1.v.B": x["1.v.B"] @ np.linalg.inv(gauge)}
    np.testing.assert_allclose(
        effective(delta.anchor(z, y, 0.2)[0]), expected, atol=2e-6
    )
    for rate, original in [(0, x), (1, y)]:
        result = delta.anchor(x, y, rate)[0]
        for k in x:
            np.testing.assert_array_equal(result[k], original[k])
    with pytest.raises(ValueError):
        delta.anchor(x, {}, 0.2)
    with pytest.raises(ValueError):
        delta.anchor(x, y, np.nan)


def test_block_repair_and_forecast(monkeypatch):
    class Fold:
        def snapshot(self):
            return {k: x.copy() for k, x in self.w.items()}

        def restore(self, s):
            self.w = s

        def identifier(self):
            return str(float(sum(x.sum() for x in self.w.values())))

    fold = Fold()
    start = {
        f"{i}.v.{k}": np.array([[float(k == "A")]], dtype=np.float32)
        for i in (1, 2)
        for k in "AB"
    }
    fold.w = {name: np.ones_like(v) for name, v in start.items()}
    net = SimpleNamespace(fold=fold)

    def predict(*args):
        return {
            "old": [1.0 - 3 * float(fold.w["1.v.B"].item())],
            "new": [-1.0 + 3 * float(fold.w["2.v.B"].item())],
        }

    monkeypatch.setattr(forecast, "probe", predict)
    base = {"old": [1.0], "new": [-1.0]}
    result, r = forecast.intervene(
        net, start, start, base, base, {"old"}, {}, Homeostasis(), lambda: None
    )
    assert r["choice"] == "restore.1" and r["confusion"]["tp"] == 1
    assert result["new"][0] > 0 and result["old"][0] > 0
    assert r["prediction"] == r["unrepaired"]
    assert fold.w["1.v.B"].item() == 0 and fold.w["2.v.B"].item() > 0
    assert forecast.forecast_counts(
        {"x": [1] * 4}, {"x": [1, 1, -1, -1]}, {"x": [1, -1, 1, -1]}, {"x"}
    ) == dict(tp=1, fp=1, tn=1, fn=1)
    with pytest.raises(ValueError):
        Homeostasis(interval=0)


def test_paired_memory_and_abstention():
    words = ["oat blue", "rice red"] * 3
    x = np.array([[1.0, -1.0], [-1.0, 1.0]] * 3)
    view = View(
        x, x, tuple(cues(w, list(w)) for w in words), tuple(tuple(w) for w in words)
    )
    labels = ["send blue parcel", "return red parcel"] * 3
    rows = [dict(skill="shipment", answer=a) for a in labels]
    t = SequenceTable(view, rows, ["shipment"])
    assert combine(["none"] * 6, t.suggestions(view), 0.05) == labels
    assert combine(["none"] * 6, t.suggestions(view), None) == ["none"] * 6
    assert min(t.support) > 0.5
    assert all(
        v[0] is None for v in SequenceTable(view, rows, ["other"]).suggestions(view)
    )
    base = dict(shipment=labels)
    panel = dict(shipment=rows)
    checks = {"shipment": lambda a, b: a == b}
    assert calibrate(panel, base, {"shipment": t.suggestions(view)}, checks) is None
    assert (
        calibrate(
            panel, {"shipment": ["?"] * 6}, {"shipment": t.suggestions(view)}, checks
        )
        is not None
    )


def test_real_torch_cycle(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_generative import tiny
    from origami.evolve.job import DEFAULTS, _open
    from origami.unified.shared import _panel, _fit, _exact
    from origami.unified.homeostasis import Cycle
    from origami.unified.qualification import _step

    with _open(
        str(tiny(tmp_path)), "hf", dict(DEFAULTS, rank=2, depth=2, tokens=4, stop="eos")
    ) as net:
        net._runtime_single = True

        def data(a):
            return {
                k: [
                    dict(
                        prompt=f"answer {a+i+j}",
                        answer="answer " + ("red" if j % 2 else "blue"),
                    )
                    for j in range(4)
                ]
                for k, i in [("one", 0), ("two", 5)]
            }

        seen = set()
        dev = data(14)
        bank = _panel(net, data(0), seen)
        witnesses = _panel(net, dev, seen)
        check = lambda: None
        cycle = Cycle(
            Homeostasis(interval=1), net, {"one"}, bank, data(0), witnesses, check
        )
        initial = net.fold.identifier()
        trace, prev, *_ = _fit(
            net,
            bank,
            dev,
            dict.fromkeys(dev, _exact),
            "inherit",
            None,
            check,
            cycle=cycle,
            policy="relational",
            lr=0.002,
            seed=88,
            epochs=1,
            norm_cap=0.2,
        )
        assert len(cycle.log["segments"]) == 2 and len(cycle.log["support"]) == 2
        assert net.work["updates"] == 2
        for row in trace["rounds"][0]["steps"]:
            _step(row, row["batch"], "relational")
        assert net.fold.identifier() != initial
        net.fold.restore(prev)
        assert net.fold.identifier() == initial


def test_controller_rules():
    from origami.unified.homeostasis import plan

    checks = {"key": lambda a, b: a == b}
    dev = {"key": [dict(answer="show"), dict(answer="change")]}
    start = {"key": ["show", "show"]}
    resolved = {"key": ["show", "change"]}
    mem = dict(development={"key": [[None, 0], ["change", 0.5]]}, threshold=0.1)
    assert plan("auto", dev, start, mem, checks) == "memory"
    assert plan("auto", dev, resolved, mem, checks) == "preserve"
    assert plan("auto", dev, start, None, checks) == "train"
    assert plan("auto", dev, start, dict(mem, threshold=None), checks) == "train"
    assert plan("consolidate", dev, resolved, mem, checks) == "train"
    for key, arg in (
        ("rate", 0),
        ("mode", "guess"),
        ("reserve", float("nan")),
        ("interval", True),
        ("max_blocks", 17),
    ):
        with pytest.raises(ValueError):
            Homeostasis(**{key: arg})


def test_protection_and_opposing_directions():
    from origami.unified.homeostasis import guidance

    logs = dict(
        reference={"a": [2, 3], "b": [2, 3]}, teacher={"a": [2, -1], "b": [2, 3]}
    )
    priority = guidance(
        [("a", 0), ("b", 0)],
        {"a", "b"},
        Homeostasis(mode="no_memory"),
        logs,
        {"a": [-1, 3], "b": [2, 3]},
    )
    assert priority["multiplier"][0] > priority["multiplier"][1]
    assert priority["floor"] == pytest.approx([1.2, 0, 1.2, 1.8])
    assert guidance([], set(), Homeostasis(mode="anchor"), {}, None) is None


def test_independent_memory_veto():
    from origami.unified.sequence_memory import assess_memory
    from origami.unified.shared import _exact

    panel = {"new": [{"answer": "a"}, {"answer": "b"}]}
    previous = {"new": ["a", "a"]}
    protected = {"control": [{"answer": "x"}]}
    old_guard = {"control": ["x"]}
    transfer = {"new": panel["new"] * 2}
    extra = dict(before={"new": ["a", "a"] * 2}, routed={})
    weak = [["a", 0.7], ["b", 0.8]]
    mem = dict(
        threshold=0.2,
        audit={"new": weak},
        transfer={"new": weak * 2},
        protected={"control": [[None, 0]]},
        min_pairs=0.5,
    )

    def decision():
        return assess_memory(
            mem,
            panel,
            protected,
            transfer,
            {"new": _exact},
            set(),
            previous,
            {},
            old_guard,
            old_guard,
            extra,
        )

    assert decision()["passed"]
    mem["protected"]["control"] = [["b", 0.55]]
    assert "control: prior protection" in decision()["reasons"]
    mem["protected"]["control"] = [[None, 0]]
    mem["transfer"]["new"][-1] = ["b", 0.1]
    assert decision()["reasons"] == ["new: no new transfer family"]


def test_temporary_loss_cannot_cross_epoch(monkeypatch):
    init = {f"1.v.{k}": np.array([[float(k == "A")]], dtype=np.float32) for k in "AB"}

    class Fold:
        state = init

        def snapshot(self):
            return self.state

        def restore(self, state):
            self.state = state

        def identifier(self):
            return str(float(self.state["1.v.B"].item()))

    fold = Fold()
    net = SimpleNamespace(fold=fold, work={"updates": 0})
    start = {"old": [1.0], "new": [-1.0]}

    cfg = Homeostasis(mode="recovery", interval=1)
    # A single harmful block can immediately be repaired. With no recovery
    # possible in either block, test the earlier epoch snapshot explicitly.
    prior = {**init, **{n.replace("1.", "2."): v for n, v in init.items()}}
    fold.state = {n: np.ones_like(v) for n, v in prior.items()}
    monkeypatch.setattr(forecast, "probe", lambda *a: {"old": [-1.0], "new": [1.0]})
    current, d = forecast.intervene(
        net, prior, prior, start, start, {"old"}, {}, cfg, lambda: None
    )
    assert "revert" not in d["options"] and current["old"] == [-1.0]
    segment = fold.state
    result, d = forecast.intervene(
        net,
        segment,
        prior,
        current,
        start,
        {"old"},
        {},
        cfg,
        lambda: None,
        boundary=(prior, start),
    )
    assert d["choice"] == "revert" and result == start and fold.state is prior
    safe = {"old": [0.1], "new": [2.0]}
    assert (
        forecast.select(
            start, {"old"}, 0.6, {"revert": start, "anchored": safe}, recovery=True
        )
        == "anchored"
    )
