"""Directional objectives, transfer decisions and bounded composition."""

import os
from copy import deepcopy
from itertools import product
import numpy as np
import pytest
from origami import EvolveConfig, RSI
from origami.evolve import reciprocal_loss, RelationSpace, MasteryGate, validate_report


def test_reciprocal():
    t = pytest.importorskip("torch")
    import torch.nn.functional as F

    z = t.randn(7, 2, 5, generator=t.Generator().manual_seed(24), requires_grad=True)
    y = t.arange(7) % 5
    rev = [4, 3, 2, 1, 0]
    loss = reciprocal_loss(z, y, rev, backend="torch")
    per = F.cross_entropy(
        z.reshape(-1, 5), t.stack([y, 4 - y], 1).flatten(), reduction="none"
    )
    assert loss >= per.reshape(-1, 2).max(1).values.mean()
    t.testing.assert_close(loss, reciprocal_loss(z.flip(1), 4 - y, rev, backend="hf"))
    loss.backward()
    assert z.grad.isfinite().all() and (z.grad.abs().sum((0, 2)) > 0).all()
    same = t.stack([z[:, 0], z[:, 0].flip(1)], 1)
    t.testing.assert_close(
        reciprocal_loss(same, y, rev, backend="hf"), F.cross_entropy(z[:, 0], y)
    )
    for bad in [[1, 2, 0, 3, 4], [2, 1, 2, 3, 4], [1, 0], rev[:4] + [-1]]:
        with pytest.raises(ValueError):
            reciprocal_loss(z, y, bad, backend="hf")
    with pytest.raises(ValueError):
        reciprocal_loss(z, y - 1, rev, backend="hf")


def compass():
    return RelationSpace.compass({str(i): str(8 - i) for i in range(9)})


def answer(q):
    v = np.array([(int(i) % 3 - 1, int(i) // 3 - 1) for i in q])
    return str(4 + np.sign(v.sum(0)) @ [1, 3])


def test_mastery_gate():
    g = MasteryGate()
    r = dict(
        train=dict(n=20, correct=39, pairs=19),
        dev=dict(n=4, correct=7, pairs=3, weak=0.2),
    )
    h = [r, r]
    assert g.observe(h)["action"] == "compose_new"
    assert g.select(h * 2)[0] == 1
    session = compass().session()
    assert g.advance(h[:1], session, answer, budget=3)["action"] == "rehearse"
    assert (
        g.advance(h, session, answer, budget=3, protected_losses=1)["action"]
        == "preserve"
    )
    r["dev"].update(correct=6, pairs=2)
    assert (
        g.advance(h, session, answer, budget=3, novel=True)["action"]
        == "review_wording"
    )
    assert not session.trace
    assert g.advance(h, session, answer, budget=1)["action"] == "review_relation"
    assert g.advance(h, session, answer, budget=2)["action"] == "ready"
    assert len(session.trace) <= 3
    with pytest.raises(ValueError):
        g.observe([{**r, "epoch": 0}, {**r, "epoch": 2}])
    r["dev"]["correct"] = 7
    with pytest.raises(ValueError):
        g.observe(h)


def test_grid():
    grid = compass()
    assert len(grid) == 48
    s = grid.session()
    assert s.compose(["1", "7"]) == "4" and len(s.alternatives(["0", "1"])) == 6
    assert s.compose(["0", "1"]) is None
    with pytest.raises(ValueError):
        s.compile()
    s.teach(answer, budget=3)
    code = s.compile()
    triples = list(product(range(9), repeat=3))
    assert code.predict(triples).tolist() == [int(answer(v)) for v in triples]
    assert code.compose(["1", "1", "7"]) == "1"
    assert code.predict([[-1, -1], [3, -1]]).tolist() == [-1, 3]
    for bad in [[[-1, 2]], [[2.0, 3.0]], [[9, 2]], [[1, -2]]]:
        with pytest.raises(ValueError):
            code.predict(bad)
    s.observe(["1", "7"], "0")
    assert s.blocked and not s.resolved and s.compose(["1", "7"]) is None
    with pytest.raises(ValueError):
        s.compile()
    assert grid.session().remaining == 48
    t = grid.session(targets=[("1", "7")])
    assert t.resolved and t.ask() is None and t.compose(["0", "1"]) is None
    t = grid.session()
    q = t.ask()
    t.teach(lambda q: None, budget=1)
    assert t.remaining == 48 and len(t.trace) == 1 and t.ask() != q
    with pytest.raises(ValueError, match="Verifier"):
        t.teach(lambda q: ["wrong type"], budget=1)
    assert t.remaining == 48 and len(t.trace) == 2
    assert t.trace[-1]["answer"] is None


def test_rejections():
    with pytest.raises(ValueError):
        RelationSpace.compass({"s": "a"})
    with pytest.raises(ValueError):
        RelationSpace([{"s": (0,), "b": (1,), "c": (1,)}])
    with pytest.raises(ValueError):
        EvolveConfig(receiver_weight=1, candidates=2)
    with pytest.raises(ValueError):
        RSI.mastery(RSI.example().lesson(), weight=-1)


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_real_round(tmp_path, backend):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Requires Metal")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_rsi import tiny_case

    t, path, cfg = tiny_case(tmp_path)
    data = t.lesson()
    data["settings"].update(dict(cfg, steps=3, rounds=1))
    task = RSI.mastery(data)
    assert not data["settings"].get("receiver_weight")
    out = tmp_path / "mastery"
    result = task.run(
        path,
        device="cpu" if backend == "hf" else "auto",
        backend=backend,
        out=out,
        records=True,
    )
    report = result["report"]
    validate_report(report)
    assert task.verify_run(out)["integrity"] == "bound"
    r = report["rounds"][0]
    assert r["training"]["receiver_loss"] > 0
    assert r["mastery"]["teaching"]["pairs"] == len(data["lessons"]) // 2
    broken = deepcopy(report)
    broken["rounds"][0]["mastery"]["action"] = "force"
    with pytest.raises(ValueError):
        validate_report(broken)


def test_schedule():
    from origami.evolve import MasterySchedule

    first, second = [MasterySchedule([1] * 4 + [2] * 4, seed=7) for _ in range(2)]
    assert sorted(first.sweep()) == list(range(8))
    second.sweep()
    margins = np.ones((8, 2))
    margins[[0, 1, 4], 1] = -1
    for _ in range(5):
        batch = first.sweep(margins)
        assert batch == second.sweep(margins)
        assert first.receipt["frontier"] == 1 and first.receipt["reviews"] == 2
        assert len(set(batch)) >= 6 and len(batch) == 8
        assert max(batch.count(i) for i in batch) <= 2
    margins[:4] = 1
    first.sweep(margins)
    assert first.receipt["frontier"] == 2
    assert len(set(first.sweep(abs(margins)))) == 8
    assert first.receipt["frontier"] is None and sum(first.uses) == 64
    with pytest.raises(ValueError):
        first.sweep()
    with pytest.raises(ValueError):
        first.sweep(np.full((8, 2), np.nan))


@pytest.mark.skipif(os.getenv("ORIGAMI_TEST_METAL") != "1", reason="Requires Metal")
def test_mlx_gradients_match():
    t = pytest.importorskip("torch")
    import mlx.core as mx

    z = np.random.default_rng(310).normal(size=(11, 2, 7)).astype(np.float32)
    y = np.arange(11) % 7
    reverse = list(reversed(range(7)))
    pt = t.tensor(z, requires_grad=True)
    loss = reciprocal_loss(pt, t.tensor(y), reverse, backend="hf")
    loss.backward()
    value, grad = mx.value_and_grad(
        lambda x, target: reciprocal_loss(x, target, reverse, backend="mlx")
    )(mx.array(z), mx.array(y))
    np.testing.assert_allclose(value.item(), loss.item(), atol=2e-6)
    np.testing.assert_allclose(np.asarray(grad), pt.grad.numpy(), atol=2e-6)


def test_pool():
    from origami.evolve import reciprocal_readout

    inv = [2, 1, 0]
    z = np.array(
        [[[4, 0, 0], [0, 0, 2]], [[1, 0, 0], [3, 0, 0]], [[1, 0, 0], [1, 0, 0]]],
        dtype=float,
    )
    r = reciprocal_readout(z, inv)
    assert r["classes"].tolist() == [[0, 2], [2, 0], [-1, -1]]
    assert r["agree"].tolist() == [True, False, False]
    assert r["weak_margin"][:2].tolist() == [2.0, -1.0]
    assert np.array_equal(
        reciprocal_readout(z[:, ::-1], inv)["classes"], r["classes"][:, ::-1]
    )
    with pytest.raises(ValueError):
        reciprocal_readout(np.full_like(z, np.nan), inv)
