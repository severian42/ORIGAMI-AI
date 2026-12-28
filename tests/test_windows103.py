"""A pre-update score belongs to the weights that made the prediction."""

from copy import deepcopy
import math
from types import SimpleNamespace
import numpy as np
import pytest

from origami.evolve.artifacts import digest
from origami.unified import ConsolidationWindows as Windows
from origami.unified import shared, windows


def test_bounds_and_abstention():
    for bad in (False, 0, 33, 1.5):
        with pytest.raises(ValueError):
            Windows(history=bad)
    with pytest.raises(ValueError):
        Windows(mode="anything")
    with pytest.raises(ValueError, match="Windows"):
        shared.consolidate(None, {}, {}, audit={}, protected={}, windows=Windows())
    a = dict(old=0.95, new=0.67, fork=0.9, loss=0.9)
    assert windows.nomination(Windows(), [a, a], 0, {}) is None
    for field in ("old", "new", "fork"):
        assert (
            windows.nomination(Windows(), [a, a, dict(a, **{field: 0.5})], 0, {})
            is None
        )
    assert windows.nomination(Windows(), [a, a, a], 0, {})[:2] == (3, "paired_support")
    assert windows.nomination(Windows("epoch"), [a, a, a], 0, {}) is None


def test_distinct_proposals_ties_and_protected_veto():
    a = dict(old=0.88, new=0.68, fork=0.91, loss=0.3)
    broken = dict(old=0.03, new=0.99, fork=0.8, loss=0.1)
    assert windows.nomination(Windows("loss"), [a, a, broken], 12, {})[:2] == (
        3,
        "lowest_loss",
    )
    assert windows.nomination(Windows(), [a, a, broken], 12, {}) is None
    assert (
        windows.nomination(Windows(), [a, a, a], 12, {15: ("x", (1, 0.1, -4, -2))})
        is None
    )
    assert windows.nomination(
        Windows(), [a, a, broken], 12, {15: ("x", (0, 0.1, -4, -2))}
    )[:2] == (3, "development_probe")
    strong = windows.nomination(Windows(), [a, a, a], 12, {})
    late = windows.nomination(Windows(), [a, a, a, a], 12, {})
    weak = windows.nomination(Windows(), [a, broken, a], 12, {})
    assert strong[2] == late[2] and strong[2] > weak[2]


class Fold:
    meta = {"test": "weights"}
    step = 0

    def snapshot(self):
        return {"adapter": np.array([self.step], dtype=np.float32)}

    def restore(self, snap):
        self.step = int(snap["adapter"][0])

    def relative(self):
        return self.step / 1000

    def identifier(self):
        return digest(self.snapshot(), self.meta)


def test_planted_peak_then_collapse_and_tamper(monkeypatch):
    fold = Fold()
    net = SimpleNamespace(fold=fold, _optimizer=lambda: None)
    states = []

    def advance(net, rows, policy, opt, lr):
        t = fold.step
        # Good at step 3 only. A loss emitted by update 4 describes state 3.
        err = -math.log(0.92 if 1 <= t <= 3 else 0.15)
        fold.step += 1
        return dict(contrast=[3.0, 3.0], bias=[0.0, 0.0], worst=[err] * 4, ce=[err] * 4)

    def ask(n, data, check):
        states.append(fold.step)
        return {"old": ["A", "B"], "new": ["A", "B" if fold.step == 3 else "A"]}

    monkeypatch.setattr(shared, "update", advance)
    monkeypatch.setattr(shared, "_ask", ask)
    labels = {k: [dict(answer="A"), dict(answer="B")] for k in ("old", "new")}

    def trial(mode):
        fold.step = 0
        states.clear()
        trace, *_ = shared._fit(
            net,
            dict.fromkeys(labels, [0] * 12),
            labels,
            dict.fromkeys(labels, shared._exact),
            "inherit",
            None,
            lambda: None,
            windows=Windows(mode),
            old={"old"},
            policy="relational",
            epochs=2,
            lr=0.001,
            norm_cap=0.3,
            seed=99,
        )
        return trace

    fixed = trial("epoch")
    assert states == [0, 6, 12] and fold.step == 6
    trace = trial("adaptive")
    assert states == [0, 3, 12] and fold.step == 3
    assert [e["window"]["endpoint"] for e in trace["rounds"]] == [
        e["identifier"] for e in fixed["rounds"]
    ]
    r = dict(
        windows=dict(mode="adaptive", history=3),
        trace=trace,
        initialization="inherit",
        lineage=["p"],
        policy="relational",
        previous_skills=["old"],
        skills=["old", "new"],
        transfer={},
        norm_cap=0.3,
    )
    windows.verify_windows(r, trace)
    result = shared.SharedResult(r, None, None)
    assert result.selected_step == 3 and not result.passed
    assert result.window_history()[1]["reason"] == "fallback"
    assert result.window_history()[0]["correct"] == 4
    for change in ("step", "signals", "chosen", "drop", "bound", "hash"):
        altered = deepcopy(r)
        epoch = altered["trace"]["rounds"][0]
        w = epoch["window"]
        if change == "step":
            w["step"] += 1
        if change == "signals":
            w["readings"][0]["new"] = 0
        if change == "chosen":
            epoch["identifier"] = w["endpoint"]
        if change == "drop":
            epoch.pop("window")
        if change == "bound":
            w["end_norm"] = 0.32
        if change == "hash":
            w["identifiers"][1] = "z" * 64
        with pytest.raises(ValueError, match="window"):
            windows.verify_windows(altered, altered["trace"])
    trace["selected"] = 2
    with pytest.raises(ValueError, match="changed"):
        result.window_history()


def test_transformers_adamw_resume_matches_original(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_generative import tiny
    from origami.evolve.job import DEFAULTS, _open

    with _open(
        str(tiny(tmp_path)), "hf", dict(DEFAULTS, rank=2, depth=2, tokens=4, stop="eos")
    ) as net:
        net._runtime_single = True

        def panel(start):
            return {
                k: [
                    dict(
                        prompt=f"answer {start+i+j}",
                        answer="answer " + ("red" if j % 2 else "blue"),
                    )
                    for j in range(10)
                ]
                for k, i in (("old", 0), ("new", 10))
            }

        seen = set()
        bank = shared._panel(net, panel(0), seen)
        dev = panel(20)
        base = net.fold.snapshot()

        def trial(cfg):
            net.fold.restore(base)
            trace, *_ = shared._fit(
                net,
                bank,
                dev,
                dict.fromkeys(bank, shared._exact),
                "inherit",
                None,
                lambda: None,
                windows=cfg,
                old={"old"},
                policy="relational",
                epochs=2,
                seed=68,
                lr=0.003,
                norm_cap=0.4,
            )
            return trace["rounds"]

        original = trial(None)
        for mode in ("epoch", "adaptive", "loss"):
            path = trial(Windows(mode))
            for a, b in zip(original, path, strict=True):
                assert a["steps"] == b["steps"]
                assert a["identifier"] == b["window"]["endpoint"]
                if mode == "loss":
                    assert b["identifier"] != a["identifier"]


def test_published_recount_and_prior_answer_regression():
    import json
    from pathlib import Path
    import runpy

    root = Path(__file__).resolve().parents[1]
    recount = runpy.run_path(str(root / "examples/windows103/recount.py"))["recount"]
    data = json.loads((root / "benchmarks/windows103.json").read_text())
    assert recount(data) == {
        "epoch": ([0, 4, 0], False),
        "loss": ([0, 0, 0], False),
    }
    run = data["runs"]["1032-adaptive"]
    assert run["selected"] == 19 and run["passed"]
    calendar = run["proposal"]["calendar"]
    assert data["parent"]["calendar"]["correct"] == calendar["correct"] == 36
    assert calendar["gained"] == calendar["lost"] == 1
    calendar["lost"] = 0
    with pytest.raises(ValueError, match="calendar"):
        recount(data)
