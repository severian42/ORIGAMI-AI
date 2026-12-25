"""Behavioural and live-backend tests for bounded strategy discovery."""

import os
import json
import numpy as np
import pytest
from origami.evolve import StrategyDiscovery, DiscoveryFrame


def frame(name="root", i=0, x=None, old=True, **kw):
    x = np.full((4, 2), -2.0) if x is None else np.array(x, float)
    f = dict(
        checkpoint=f"{name}{i}",
        keys=list("abcd"),
        targets=[[0, 1]] * 4,
        scores=np.stack([x[:, 0], -x[:, 1]], 1)[:, :, None] * np.array([1.0, -1.0]),
        parent=None if i == 0 else "root0" if i == 1 else f"{name}{i-1}",
        block=i,
        work=2 if i else 0,
        protected={"old": old},
    )
    return DiscoveryFrame(**dict(f, **kw))


def test_budget_replay():
    calls = []
    closed = []

    def branch(k):
        try:
            for i in range(1, 11):
                calls.append((k, i))
                ok = [[2.0, 2.0]] * 3 + [[-1, -1]]
                yield frame(k, i, None if k == "late" and i == 1 else ok)
        finally:
            closed.append(k)

    def make():
        return {k: branch(k) for k in ("late", "stable", "third")}

    p = StrategyDiscovery()
    report = p.run(frame(), make())
    assert report["winner"] == "stable" and report["checkpoint"] == "stable1"
    assert report["charged"] == 24 and report["discarded"] == 4
    assert len(calls) == 12 and calls[-1] == ("stable", 8)
    assert set(closed) == set(make())
    assert p.verify(frame(), make(), json.loads(json.dumps(report)))
    report["winner"] = "late"
    with pytest.raises(ValueError, match="reproduce"):
        p.verify(frame(), make(), report)
    assert StrategyDiscovery(rule="accuracy").run(frame(), make())["winner"] == "late"


def test_pair_linkage():
    a = [[1, 1], [1, 1], [-1, -1], [-1, -1]]
    b = [[1, -1], [1, -1], [-1, 1], [-1, 1]]
    options = {
        k: [frame(k, i, v) for i in (1, 2)] for k, v in [("diff", b), ("aligned", a)]
    }
    assert StrategyDiscovery(4).run(frame(), options)["winner"] == "aligned"
    assert (
        StrategyDiscovery(4, rule="accuracy").run(frame(), options)["winner"] == "diff"
    )
    assert (
        StrategyDiscovery(4, rule="shifted").run(frame(), options)["winner"] == "diff"
    )


def test_refuse_losses():
    yes = [[1, 2]] * 4
    trials = {"a": [frame("a", i, yes, old=i == 1) for i in (1, 2)]}
    r = StrategyDiscovery().run(frame(), trials)
    assert r["winner"] is None and r["unused"] == 10 and r["action"] == "preserve"
    with pytest.raises(ValueError, match="protected"):
        StrategyDiscovery().run(frame(old=False), trials)
    trials = {
        "a": [frame("a", i, yes if i == 3 else None, old=i != 3) for i in (1, 2, 3)]
    }
    r = StrategyDiscovery(3).run(frame(), trials)
    assert r["checkpoint"] == "root0" and r["block"] == 0
    with pytest.raises(TypeError):
        frame().protected["x"] = False


@pytest.mark.parametrize(
    "bad",
    [
        {"work": 1},
        {"parent": "root0"},
        {"targets": [[1, 0]] * 4},
        {"keys": list("dbca")},
        {"protected": {}},
    ],
)
def test_reject_mismatch(bad):
    with pytest.raises(ValueError):
        StrategyDiscovery(2).run(frame(), {"a": [frame("a", 1), frame("a", 2, **bad)]})


def test_validation():
    for kw in [
        dict(keys=["a"] * 4),
        dict(scores=np.full((4, 2, 2), np.nan)),
        dict(protected={"a": True}),
        dict(targets=[[0, 2]] * 4),
    ]:
        with pytest.raises(ValueError):
            frame(**kw)
    with pytest.raises(ValueError):
        StrategyDiscovery(2).run(frame(), dict(a=[], b=[]))
    with pytest.raises(ValueError, match="ended"):
        StrategyDiscovery(2).run(frame(), dict(a=[]))


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_live(tmp_path, backend, monkeypatch):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Requires Metal")
    from test_generative import tiny
    from origami.evolve import Evolve, EvolveConfig

    path = tiny(tmp_path, "Qwen3")
    cfg = EvolveConfig(depth=2, rank=2, tokens=6, batch=4, candidates=0)
    rows = [dict(id=str(i), x=[f"red {i}", f"blue {i}"], y=i % 2) for i in range(10)]
    with Evolve(
        path, backend=backend, device="cpu" if backend == "hf" else "auto", config=cfg
    ) as e:
        start = e.fold.identifier()
        before = dict(e.work)
        args = dict(
            labels=["red", "blue"],
            inverse=[1, 0],
            train=rows[:4],
            development=rows[4:8],
            holdout=rows[8:],
            plan=StrategyDiscovery(8),
        )
        report = e.discover(**args, keep_evidence=True)
        copy = json.loads(json.dumps(report, sort_keys=True))
        assert StrategyDiscovery.verify_decision(copy)
        copy["evidence"]["reference"]["scores"][0][0][0] += 1.0
        with pytest.raises(ValueError):
            StrategyDiscovery.verify_decision(copy)
        r = report["receipt"]
        assert sorted(map(len, r["history"].values())) == [2, 2, 4]
        assert r["charged"] == 16 == report["work"]["updates"]
        assert report["holdout"]["pairs"] == 2
        assert e.fold.identifier() == start and e.work == before
        assert all(items[0]["checkpoint"] != start for items in r["history"].values())
        fixed = e.discover(**dict(args, strategies=(r["winner"],), holdout=()))
        assert fixed["receipt"]["history"][r["winner"]][:4] == r["history"][r["winner"]]
        with pytest.raises(ValueError):
            e.discover(**dict(args, development=rows[:3]))
        with pytest.raises(ValueError):
            e.discover(**dict(args, holdout=rows[:1]))
        assert e.fold.identifier() == start and e.work == before
        forward = e._forward

        def fail(batch):
            if e.work["updates"] >= 1:
                raise ArithmeticError("Broken sensor")
            return forward(batch)

        monkeypatch.setattr(e, "_forward", fail)
        with pytest.raises(ArithmeticError, match="sensor"):
            e.discover(**args)
        assert e.fold.identifier() == start and e.work == before


def test_binary_collapse_and_distinct_multiclass_penalty():
    torch = pytest.importorskip("torch")
    from origami.evolve import reciprocal_loss

    for c in (2, 3):
        # Each orientation has a challenger at +2. With three classes
        # the challengers can be different after aligning the labels.
        forward = [0.0, 2.0] + [-1.0] * (c - 2)
        aligned = [0.0] + [-1.0] * (c - 2) + [2.0]
        z = torch.tensor([[forward, aligned[::-1]]])
        inv = list(reversed(range(c)))
        actual = reciprocal_loss(z, torch.tensor([0]), inv, backend="hf")
        worst = torch.nn.functional.cross_entropy(
            z.reshape(2, c), torch.tensor([0, c - 1]), reduction="none"
        ).max()
        if c == 2:
            torch.testing.assert_close(actual, worst)
        else:
            assert actual.item() > worst.item() + 0.4


def test_receiver_collapse():
    from origami.evolve.paired_search import _readout

    z = [[[4.0, 0.0], [2.0, 0.0]]] * 4
    d = _readout(frame(scores=z), [1, 0])
    assert d["constant"] and d["choices"] == [8, 0]
    assert d["complete"] == 0 and d["pooled"] == 4
    d = _readout(frame(scores=np.zeros((4, 2, 2))), [1, 0])
    assert not d["constant"] and d["ties"] == 8 and d["pooled"] == 0
