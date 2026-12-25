"""Adaptive receiver controls, held source isolation and native backend restoration."""

import os, json
from dataclasses import replace
import numpy as np
import pytest
from origami.evolve import ReceiverFrame, ReceiverPolicy, Evolve, EvolveConfig

Y = np.arange(16) % 2
KEYS = [str(i) for i in range(16)]
REV = [1, 0]


def frame(mode, step=0, old=True):
    pair = np.stack([Y, 1 - Y], 1)
    good = np.eye(2)[pair] * 3.0
    empty = np.zeros_like(good)
    if mode == "biased":
        z = good + np.array([12.0, 0.0])
    elif mode == "bad":
        z = empty
    elif mode == "good":
        z = good
    else:
        raise ValueError()
    return ReceiverFrame(
        f"ck-{step}", KEYS, Y, z[:, None], {"past": old}, step, "ck-0" if step else None
    )


def run(f, *trials, p=None):
    p = p or ReceiverPolicy()
    return p.run(f, calibration_size=8, inverse=REV, trials=trials)


def test_bias_recovery_and_early_exit():
    f = frame("biased")

    def expensive():
        raise AssertionError("Should not open a training branch")
        yield

    p = ReceiverPolicy()
    d = p.run(f, calibration_size=8, inverse=REV, trials=expensive())
    assert d["choice"]["action"] == "calibrate" and d["choice"]["method"] == "pool"
    assert d["diagnostics"][0]["constant"]
    assert d["training_skipped"] and d["updates_spent"] == 0
    assert p.verify(json.loads(json.dumps(d)), f)
    z = f.scores[:4, 0]
    v = p.predict(d, z, checkpoint="ck-0", form=0)
    np.testing.assert_array_equal(v[:, 0], Y[:4])
    np.testing.assert_array_equal(v[:, 1], 1 - Y[:4])
    with pytest.raises(ValueError):
        p.predict(d, z, checkpoint="stale", form=0)
    with pytest.raises(ValueError):
        p.predict(d, z, checkpoint="ck-0", form=1)
    d["choice"]["action"] = "train"
    with pytest.raises(ValueError):
        p.verify(d, f)
    with pytest.raises(ValueError):
        p.predict(d, z, checkpoint="ck-0", form=0)


def test_actions_and_protection():
    assert run(frame("good"))["choice"]["action"] == "preserve"
    f = frame("bad")
    r = run(f, frame("good", 4))
    assert r["choice"]["action"] == "train" and r["updates_spent"] == 4
    assert r["training_gate"]["accept"]
    r = run(f, frame("good", 4, old=False))
    assert r["choice"]["action"] == "preserve" and r["training_gate"] is None
    assert r["results"][-1]["lost"] == 1 and r["updates_spent"] == 4
    assert (
        ReceiverPolicy.predict(r, f.scores[:, 0], checkpoint=f.checkpoint, form=0) == -1
    ).all()
    r = run(f, frame("good", 4), p=ReceiverPolicy(max_updates=0))
    assert r["training_skipped"] and r["choice"]["action"] == "preserve"


def test_no_gain_from_permuting_answer_slots_or_constant_shifts():
    from origami.evolve.receiver import _fit, _apply

    rng = np.random.default_rng(3600)
    z = rng.normal(size=(48, 2, 4))
    target = rng.integers(4, size=len(z))
    order = np.array([3, 0, 1, 2])
    inv = np.array([3, 2, 1, 0])
    moved = np.argsort(order)[inv[order]]
    for m in ("residual", "ridge", "pool", "center"):

        def predict(z, targets, v):
            w = _fit(m, z[:32], targets[:32], v)
            out = _apply(m, z[32:], v, w)
            return out - out.mean(2, keepdims=True)

        before = predict(z, target, inv)
        after = predict(
            z[:, :, order] + rng.normal(size=(48, 2, 1)),
            np.argsort(order)[target],
            moved,
        )
        np.testing.assert_allclose(before[:, :, order], after, atol=1e-11)


def test_learned_correction_and_wrong_pair_control():
    from origami.evolve.receiver import _fit, _apply

    # Balanced interaction. Neither sign predicts the class independently.
    a = np.tile([0.2, 0.2, -0.2, -0.2], 16)
    b = np.tile([0.2, -0.2, -0.2, 0.2], 16)
    y = (a * b < 0).astype(int)
    for signal in (a, b):
        assert np.mean(y[signal > 0]) == np.mean(y[signal < 0]) == 0.5
    z = np.stack([np.stack([a, -a], 1), np.stack([-b, b], 1)], 1)
    inv = np.array([1, 0])
    w = _fit("residual", z[:32], y[:32], inv)
    assert np.all(_apply("residual", z[32:], inv, w)[:, 0].argmax(1) == y[32:])
    w2 = _fit("ridge", z[:32], y[:32], inv)
    assert np.mean(_apply("ridge", z[32:], inv, w2)[:, 0].argmax(1) == y[32:]) <= 0.5
    f = ReceiverFrame("start", list(map(str, range(64))), y, z[:, None])
    d = ReceiverPolicy().run(f, calibration_size=32, inverse=REV)
    assert d["choice"]["method"] == "residual" and d["choice"]["pairs"] == 32
    bad = ReceiverPolicy(rule="shifted").run(f, calibration_size=32, inverse=REV)
    assert bad["results"][-1]["items"] < 64
    rival = ReceiverPolicy(rule="interaction").run(f, calibration_size=32, inverse=REV)
    assert rival["choice"]["pairs"] == 32
    assert rival["choice"]["method"] == "product"


def test_validation_and_budget():
    f = frame("bad")
    for kwargs in (
        dict(keys=["x"] * 16),
        dict(scores=np.full(f.scores.shape, float("inf"))),
        dict(targets=Y + 3),
        dict(protected={"0": True}),
    ):
        with pytest.raises(ValueError):
            replace(f, **kwargs)
    for kwargs in (
        dict(keys=KEYS[::-1]),
        dict(parent="x"),
        dict(targets=1 - Y),
        dict(updates=300),
        dict(protected={}),
    ):
        with pytest.raises(ValueError):
            run(f, replace(frame("good", 1), **kwargs))
    for kwargs in (
        dict(max_updates=-1),
        dict(sufficient=float("nan")),
        dict(min_gain=2),
        dict(rule="unknown"),
    ):
        with pytest.raises(ValueError):
            ReceiverPolicy(**kwargs)
    with pytest.raises(ValueError):
        run(frame("good", old=False))
    with pytest.raises(ValueError):
        ReceiverPolicy().run(f, calibration_size=8, inverse=[1, 1])
    with pytest.raises(ValueError):
        f.targets[0] = 1

    def stream():
        yield frame("good", 4)
        raise AssertionError("Over budget")

    r = ReceiverPolicy(max_updates=4).run(
        f, calibration_size=8, inverse=REV, trials=stream()
    )
    assert r["updates_spent"] == 4


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_real_engine(tmp_path, backend, monkeypatch):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Requires Metal")
    from test_generative import tiny

    path = tiny(tmp_path, "Qwen3")
    cfg = EvolveConfig(depth=2, rank=2, tokens=6, batch=4, candidates=0)
    rows = [
        dict(
            id=str(i),
            x=[f"red {i}", f"blue {i}"],
            alt=[f"more red {i}", f"more blue {i}"],
            y=i % 2,
        )
        for i in range(12)
    ]
    kwargs = dict(
        train=rows[:4],
        development=rows[4:8],
        labels=["red", "blue"],
        inverse=[1, 0],
        epochs=(1, 3),
    )
    with Evolve(
        path, backend=backend, device="auto" if backend == "mlx" else "cpu", config=cfg
    ) as e:
        key = e.fold.identifier()
        old = dict(e.work)
        r = e.engineer_receiver(
            **kwargs, policy=ReceiverPolicy(sufficient=None, max_updates=6)
        )
        assert (
            "6 updates spent" in r.explain() and "No previous successes" in r.explain()
        )
        assert r.verify() and r.work["counters"]["updates"] == 6
        assert len(r.report["frames"]) == 3
        assert e.fold.identifier() == key and e.work == old
        result = r.predict(rows[8:])
        assert len(result["rows"]) == 4
        assert result["work"]["vocab_rows"] == 8
        assert e.fold.identifier() == key and e.work == old
        with pytest.raises(ValueError):
            r.predict(rows[:2])
        with pytest.raises(ValueError):
            e.engineer_receiver(**kwargs, policy=ReceiverPolicy(max_updates=5))
        with pytest.raises(ValueError):
            e.engineer_receiver(**dict(kwargs, development=rows[:4]))
        cheap = e.engineer_receiver(
            **dict(kwargs, train=rows[:3]), policy=ReceiverPolicy(max_updates=0)
        )
        assert (
            cheap.report["training_skipped"] and cheap.work["counters"]["updates"] == 0
        )
        # Exercise rebinding even when the random network itself would abstain.
        # Only panel measurements are prescribed. The optimizer and prediction
        # run through real model weights on both supported backends.
        from origami.evolve import receiver_session

        read = receiver_session._measure
        seen = []

        def instrument(engine, batch, ids):
            actual = read(engine, batch, ids)
            if len(batch) == 32:
                if engine.work["updates"] == 0:
                    return np.zeros_like(actual)
                truth = np.tile([0, 1, 0, 1, 1, 0, 1, 0], 4)
                return np.eye(2)[truth]
            seen.append(engine.fold.identifier())
            return actual

        with monkeypatch.context() as patch:
            patch.setattr(receiver_session, "_measure", instrument)
            chosen = e.engineer_receiver(
                **kwargs, policy=ReceiverPolicy(sufficient=None)
            )
            winner = chosen.report["choice"]
            assert winner["action"] == "train" and winner["updates"] == 2
            assert chosen.work["counters"]["updates"] == 6
            chosen.predict(rows[8:])
            assert seen == [winner["checkpoint"]] and key != seen[0]
            assert e.fold.identifier() == key and e.work == old
        fail = e._forward

        def crash(batch):
            if e.work["updates"] >= 1:
                raise ArithmeticError("failed sensor")
            return fail(batch)

        monkeypatch.setattr(e, "_forward", crash)
        with pytest.raises(ArithmeticError, match="failed sensor"):
            e.engineer_receiver(**kwargs, policy=ReceiverPolicy(sufficient=None))
        assert e.fold.identifier() == key and e.work == old
        monkeypatch.setattr(
            e,
            "_forward",
            lambda rows: (_ for _ in ()).throw(ArithmeticError("read error")),
        )
        with pytest.raises(ArithmeticError):
            r.predict(rows[8:])
        assert e.fold.identifier() == key and e.work == old
    with pytest.raises(RuntimeError):
        r.predict(rows[8:])


def test_native_rollback_on_failed_restore(tmp_path, monkeypatch):
    from test_generative import tiny
    from origami.evolve.receiver_session import _temporary

    path = tiny(tmp_path, "Qwen3")
    with Evolve(
        path, backend="hf", device="cpu", config=EvolveConfig(depth=2, rank=2, tokens=6)
    ) as e:

        def broken(values):
            raise ValueError("restore failure")

        monkeypatch.setattr(e.fold, "restore", broken)
        with pytest.raises(ValueError, match="restore failure"):
            with _temporary(e):
                pass
        assert e._phase == "closed"


def test_locked_template_and_cross_split_protection():
    f = frame("bad")
    z = np.concatenate([f.scores, frame("good").scores], axis=1)
    g = replace(f, scores=z)
    r = run(g)
    assert r["choice"]["action"] == "calibrate"
    assert r["choice"]["form"] == 1 and r["choice"]["method"] == "raw"
    with pytest.raises(ValueError):
        run(replace(g, protected={"0": False}))
    one = frame("bad")
    z = frame("good").scores.copy()
    z[8:] = z[8:, :, ::-1]
    r = run(one, replace(frame("good", 1), scores=z))
    assert r["choice"]["action"] == "preserve"


def test_shared_slot_offset_has_a_precise_limit():
    from origami.evolve.receiver import _apply

    # For a swap, every same-slot offset becomes the same constant in both
    # classes after averaging. A third fixed class breaks this argument.
    z = np.array([[[2.0, 1.0], [1.0, 2.0]]])
    inv = np.array([1, 0])
    for offset in ([0.0, 100.0], [7.0, -39.0]):
        before = _apply("pool", z, inv, {})
        after = _apply("pool", z + offset, inv, {})
        np.testing.assert_allclose(before, after)
    v = np.array([[[2.0, 0.0, 1.0], [1.0, 0.0, 2.0]]])
    inv = np.array([2, 1, 0])
    assert _apply("pool", v, inv, {})[0, 0].argmax() == 0
    assert _apply("pool", v + [0.0, 10.0, 0.0], inv, {})[0, 0].argmax() == 1
