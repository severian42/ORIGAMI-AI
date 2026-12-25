"""Counterfactual, leakage, gate and native checks for order-sensitive synthesis."""

from dataclasses import replace
import os
import numpy as np
import pytest
from origami.evolve import Evolve, EvolveConfig, ContextualReceiver
from origami.evolve.contextual import (
    _Data,
    _fit,
    _audit,
    _compare,
    _penalty,
    _solve,
    _compile,
    _Score,
)
from origami.evolve.context_capture import encode, measure, nuisance


def panel(i, n=24):
    m = 2 if i < 2 else 1
    target = np.arange(n) % 2
    y = np.repeat(np.stack([target, 1 - target], 1), m, axis=0).reshape(-1)
    z = np.tile(np.array([1.0, 0.0]), (len(y), 1))
    h = np.zeros((len(y), 8, 6))
    h[:, 0, 1] = 2 * y - 1
    h[:, 0, 0] = np.repeat(np.arange(n) % 3, 2 * m)
    h[:, 0, 2] = np.tile([0.0, 0.0, 1.0, 1.0], len(y) // 4)
    return _Data(
        tuple(f"{i}-{k}" for k in range(n)),
        tuple(f"{i}-{k//2}" for k in range(n)),
        target,
        z,
        h,
    )


def test_dual_matches_primal_and_orthogonal_control():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(32, 7))
    y = rng.choice([-1, 1], size=32)
    for kind in ("ridge", "contrast"):
        pred = x.T @ _solve(x @ x.T, y, 0.3, kind)
        w = np.kron(np.eye(8), np.linalg.inv(_penalty(kind)))
        direct = np.linalg.solve(x.T @ w @ x + 0.3 * np.eye(7), x.T @ w @ y)
        np.testing.assert_allclose(pred, direct, atol=1e-10)
        basis = np.linalg.qr(rng.normal(size=(7, 7)))[0]
        z = x @ basis
        np.testing.assert_allclose(
            z @ (z.T @ _solve(z @ z.T, y, 0.3, kind)), x @ pred, atol=1e-10
        )


def test_identical_outputs_opposite_hidden_answers_and_reversal():
    t, d, v, p = map(panel, range(4))
    base, new, r = _fit(t, d)
    assert _audit(t, d, v, p, base, new, r)["accepted"]
    assert len(r["search"]["ordinary"]["trials"]) == 42
    truth = v.truth
    z, h = v.z, v.h
    pred = new.predict(z, h)
    assert np.array_equal(pred, truth)
    assert np.array_equal(
        pred,
        np.array([new.predict(z[j : j + 1], h[j : j + 1])[0] for j in range(len(z))]),
    )
    swapped = h[np.arange(len(z)) ^ 1]
    assert np.array_equal(new.predict(z, swapped), 1 - truth)
    assert (base.predict(z, None) == truth).mean() == 0.5
    b = _compare(truth, base.predict(z, None), pred, v.groups)
    assert b["wins"] == 12 and b["p"] == 1 / 4096
    with pytest.raises(ValueError):
        _audit(t, d, v, replace(p, groups=t.groups), base, new, r)
    with pytest.raises(ValueError):
        _audit(t, d, v, p, base, new, dict(r, digest="bad"))
    bad = p.h.copy()
    bad[0, 0, 1] = 1
    assert "protection" in _audit(t, d, v, replace(p, h=bad), base, new, r)["reasons"]
    assert (
        "verification"
        in _audit(t, d, replace(v, h=swapped), p, base, new, r)["reasons"]
    )


def test_ties_no_signal_and_nonfinite():
    t, d, v, p = map(panel, range(4))
    with pytest.raises(ValueError):
        replace(t, h=t.h * np.nan)
    with pytest.raises(ValueError):
        replace(t, y=t.y + 3)
    with pytest.raises(ValueError):
        _fit(t, t)
    a, b = replace(t, h=t.h * 0), replace(d, h=d.h * 0)
    base, new, report = _fit(a, b)
    assert not _audit(a, b, v, p, base, new, report)["accepted"]
    assert np.all(new.predict(v.z, v.h) == -1)


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_real_single_prompt(tmp_path, backend):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Requires Metal")
    from test_generative import tiny

    f = tiny(tmp_path, "Qwen3")

    def row(i):
        return dict(
            id=str(i),
            x=[f"red {i} blue\ngreen answer", f"blue {i} red\ngreen answer"],
            alt=[
                f"more red {i} blue\ngreen answer",
                f"more blue {i} red\ngreen answer",
            ],
            y=i % 2,
        )

    examples = list(map(row, range(33)))
    settings = EvolveConfig(tokens=6, batch=4, depth=2, candidates=0)
    with Evolve(
        f, backend=backend, device="cpu" if backend == "hf" else "auto", config=settings
    ) as e:
        old = e.fold.identifier()
        work = e.work.copy()
        kwargs = dict(
            train=examples[:8],
            development=examples[8:16],
            verification=examples[16:24],
            protected=examples[24:32],
            labels=["red", "blue"],
        )
        flat = encode(e, examples[:8], ("x",), set(), set())
        _, h, _ = measure(e, flat, [2, 3], nuisance(examples[:8]), check=True)
        assert h.shape == (16, 8, 32)
        r = e.contextual_receiver(**kwargs)
        assert isinstance(r, ContextualReceiver) and r.verify() and r.explain()
        out = r.predict([dict(id="single", text=examples[32]["x"][0])])
        assert out["work"]["prompts"] == 1 and len(out["rows"]) == 1
        if not r.accepted:
            assert r.report["retained_bytes"] == 0
        with pytest.raises(ValueError):
            r.predict([dict(id="other", text=examples[0]["x"][1])])
        with pytest.raises(ValueError):
            e.contextual_receiver(**dict(kwargs, protected=examples[:8]))
        with pytest.raises(ValueError, match="multiset"):
            encode(
                e,
                [dict(row(0), x=["red blue\nanswer", "red green\nanswer"])],
                ("x",),
                set(),
                set(),
            )
        with pytest.raises(ValueError, match="question"):
            encode(
                e,
                [dict(row(0), x=["red blue\ngreen", "red green\nblue"])],
                ("x",),
                set(),
                set(),
            )
        assert e.fold.identifier() == old and e.work == work
        r._report["decision"]["accepted"] = not r.accepted
        with pytest.raises(ValueError, match="changed"):
            r.verify()
    with pytest.raises(RuntimeError):
        r.verify()


def test_zero_signal_is_not_floating_point_evidence():
    from origami.evolve.contextual import _classify

    assert _classify(np.array([-2.2e-14, 0.0, 1e-14, 1.0e-7, -1.0e-7])).tolist() == [
        -1,
        -1,
        -1,
        1,
        0,
    ]
    # Opposite answers to the same vector cancel, even when the features vary by story.
    t, d = panel(0), panel(1)

    def erase(b):
        return replace(b, h=np.repeat(b.h[::2], 2, axis=0))

    t, d = erase(t), erase(d)
    _, r, report = _fit(t, d)
    assert (r.predict(d.z, d.h) == -1).all()
    assert max(a["best"]["pairs"] for a in report["search"].values()) == 0


def test_eliminates_main_effects_and_respects_order():
    from origami.evolve.crossed import interaction, fit_grid, audit_grid

    assert interaction(np.empty((16, 0)), 2).shape == (4, 0)
    # Arbitrary additive question and document effects, known interaction.
    x = np.array([1.0, -1.0, -1.0, 1.0]) * 3
    offset = np.array([15, 15, 3, 3]) + np.array([-2, 10, -2, 10])
    np.testing.assert_equal(interaction(x + offset), [3])
    np.testing.assert_equal(interaction(offset), [0])
    np.testing.assert_equal(interaction((x + offset)[[1, 0, 3, 2]]), [-3])
    t, d, v, p = map(panel, range(4))
    base, reader, report = fit_grid(t, d)
    assert np.array_equal(reader.predict(v.z, v.h), v.y[::2])
    assert reader.size > 0
    decision = audit_grid(t, d, v, p, base, reader, report)
    assert decision["verification"]["after"] == 12
    assert decision["reasons"] == ["protection"]  # No prior success to test.
    with pytest.raises(ValueError):
        fit_grid(t, replace(d, y=np.zeros_like(d.y)))


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_crossed_api(tmp_path, backend):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Metal")
    from test_generative import tiny

    path = tiny(tmp_path, "Qwen3")

    def rows(i, j):
        return [
            dict(
                id=str(k) + "-" + str(q),
                group=str(k),
                x=[
                    f"{s} {k} {t}\n{u} answer"
                    for s, t in (("red", "blue"), ("blue", "red"))
                ],
                alt=[
                    f"more {s} {k} {t}\n{u} answer"
                    for s, t in (("red", "blue"), ("blue", "red"))
                ],
                y=(q + k) % 2,
            )
            for k in range(i, j)
            for q, u in enumerate(["red", "blue"])
        ]

    cfg = EvolveConfig(tokens=6, batch=4, depth=2, candidates=0)
    with Evolve(
        path, backend=backend, device="cpu" if backend == "hf" else "auto", config=cfg
    ) as e:
        kw = dict(
            train=rows(0, 8),
            development=rows(8, 16),
            verification=rows(16, 24),
            protected=rows(24, 32),
            labels=["red", "blue"],
        )
        with pytest.raises(ValueError):
            e.crossed_receiver(**kw, exclusive=False)
        reader = e.crossed_receiver(**kw, exclusive=True)
        assert reader.verify() and reader.explain()
        pair = rows(34, 35)
        out = reader.predict(pair)
        assert len(out["assignments"]) == 1 and out["work"]["prompts"] == 4
        with pytest.raises(ValueError):
            reader.predict(pair[:1])
        with pytest.raises(ValueError):
            reader.predict([pair[0], dict(pair[1], x=pair[1]["x"][::-1])])
        with pytest.raises(ValueError):
            reader.predict(rows(8, 9))
