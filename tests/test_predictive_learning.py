"""Correction planning on offline fixtures and real, tiny transformers."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from origami import Evolve, LearningPlan
from origami.evolve import validate_report
from origami.evolve.predictive import _direction, _probe, _rank
from origami.learning.generative import encode_rows


def test_matched_uncertainty_separation_and_reversed_task():
    # Same observed confidence. Opposite influence on the receiver.
    gradients = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0]])
    margins = np.array([[-0.5, 0.8]] * 3)
    keys = ["forward", "reverse", "orthogonal"]
    refs = np.array([[2.0, 0.0], [0.5, 0.0], [-0.25, 0.0]])
    for sign, winner in [(1, "forward"), (-1, "reverse")]:
        f, orders = _rank(
            keys, gradients, margins, sign * refs, sign * refs.mean(0), 2, 0.01, 42
        )
        assert len({r.uncertainty for r in f}) == 1
        assert f[2].gain == 0
        assert f[0].gain == pytest.approx(-f[1].gain)
        assert f[0].downside > 0
        assert orders[0][0] == orders[1][0] == winner
        assert all(len(set(x)) == 2 for x in orders)


def test_adam_direction_and_null():
    g = np.array([1.0e-8, -7.0, 0.0])
    clipped = g / (np.linalg.norm(g) + 1e-6)
    np.testing.assert_allclose(_direction(g), clipped / (abs(clipped) + 1e-8))
    np.testing.assert_array_equal(_direction(g * 0), np.zeros_like(g))


def make(tmp_path):
    from test_evolve import make_model

    path, cfg = make_model(tmp_path)
    return path, replace(
        cfg, candidates=0, rehearsal="paired", batch=4, counterfactual=0.2
    )


def panel(start):
    return [
        dict(
            pair="private-" + str(i // 2),
            prompt=str(i),
            answer=("blue" if i % 2 else "red"),
        )
        for i in range(start, start + 4)
    ]


def planning(**kw):
    return dict(
        dict(
            corrections=panel(24),
            references=panel(40),
            choices=("red", "blue"),
            verify=lambda q, y: True,
            budget=1,
        ),
        **kw,
    )


def test_read_only_real_gradients_and_replay(tmp_path, monkeypatch):
    from test_evolve import fixture_training
    from test_generative import rows

    path, cfg = make(tmp_path)
    with Evolve(path, config=cfg, device="cpu") as e:
        init = e.fold.identifier()
        pairs = encode_rows(e.tok, panel(24), set(), e.cfg, 4)
        for kind in ("train", "pair", "mean"):
            g, m = _probe(e, pairs[:2], kind)
            assert np.linalg.norm(g) > 0 and len(m) == 2
            assert all(p.grad is None for p in e.fold.params.values())
        plan = e.plan_corrections(**planning())
        assert e.fold.identifier() == init and e.work["updates"] == 0
        assert isinstance(plan, LearningPlan) and "private" not in repr(plan)
        assert "private" not in repr(plan.forecasts)
        with pytest.raises(RuntimeError):
            e.plan_corrections(**planning())
        with pytest.raises(ValueError):
            plan.job("oracle")
        args = fixture_training(e, monkeypatch)
        args.update(**plan.job(), lessons=rows(36), verify=lambda q, y: True)
        bad = dict(args, questions=list(reversed(args["questions"])))
        with pytest.raises(ValueError):
            e.fit(**bad)
        fit = e.fit(**args)
        assert fit["planning"]["gradients"] == 6
        assert [r["review"]["confirmed"] for r in fit["rounds"]] == [1, 1]
        report = e.audit(dict(target=rows(28), old=rows(32)))
        assert "private-" not in str(report)
        validate_report(report)
        for key in ("gradients", "references", "seconds"):
            bad = copy.deepcopy(report)
            bad["planning"][key] = -1
            with pytest.raises(ValueError):
                validate_report(bad)
        del report["planning"]
        with pytest.raises(ValueError):
            validate_report(report)


def test_planner_rejects_overlap_and_invalid_verification(tmp_path):
    from test_generative import rows

    path, cfg = make(tmp_path)
    with Evolve(path, config=cfg, device="cpu") as e:
        before = e.fold.identifier()
        for bad in (
            dict(verify=lambda q, y: 1),
            dict(verify=None),
            dict(budget=True),
            dict(budget=2),
            dict(references=panel(24)),
            dict(choices=("red", "red")),
            dict(
                references=[
                    dict(r, pair=p["pair"]) for r, p in zip(panel(40), panel(24))
                ]
            ),
            dict(corrections=panel(24)[:3]),
            dict(references=panel(40)[:2]),
            dict(corrections=[dict(r, answer="blue") for r in panel(24)]),
        ):
            with pytest.raises(ValueError):
                e.plan_corrections(**planning(**bad))
        assert e.work["fit_positions"] == 0 and e.fold.identifier() == before
        plan = e.plan_corrections(**planning())
        a = dict(
            **plan.job(),
            anchors=rows(0) + rows(4) + rows(8),
            lessons=rows(12),
            calibration=rows(16) + rows(20) + rows(28),
            validation=dict(target=rows(32), old=rows(36)),
            tests=dict(target=panel(40), old=rows(44)),
        )
        with pytest.raises(ValueError, match="overlap"):
            e.preflight(**a)
        with pytest.raises(ValueError, match="overlap"):
            e.fit(
                **{
                    **plan.job(),
                    "anchors": a["anchors"],
                    "validation": a["tests"],
                    "lessons": a["lessons"],
                    "verify": lambda q, y: True,
                }
            )
        assert e.fold.identifier() == before


def test_mlx_torch_planner_parity(tmp_path):
    from test_apple_evolve import metal

    metal()
    path, cfg = make(tmp_path)
    with (
        Evolve(path, config=cfg, device="cpu") as pt,
        Evolve(path, config=cfg, backend="mlx") as ml,
    ):
        ml.fold.restore({k: v.numpy() for k, v in pt.fold.snapshot().items()})
        a, b = [e.plan_corrections(**planning()) for e in (pt, ml)]
        for x, y in zip(a.forecasts, b.forecasts):
            for attr in ("gain", "downside", "alignment", "uncertainty"):
                assert getattr(x, attr) == pytest.approx(
                    getattr(y, attr), abs=2e-5, rel=0.015
                )


def test_forecast_is_the_directional_derivative(tmp_path):
    path, cfg = make(tmp_path)
    import torch

    with Evolve(path, config=cfg, device="cpu") as e:
        candidates = encode_rows(e.tok, panel(24), set(), e.cfg, 4)
        ref = encode_rows(e.tok, panel(40), set(), e.cfg, 4)
        gs, m = _probe(e, candidates[:2], "train")
        g, _ = _probe(e, ref[:2], "pair")
        direction = _direction(gs)
        start = e.fold.snapshot()

        def at(amount):
            a = 0
            state = {}
            for k, x in start.items():
                b = a + x.numel()
                state[k] = x - amount * torch.tensor(direction[a:b]).reshape(x.shape)
                a = b
            e.fold.restore(state)
            with torch.no_grad():
                z, _ = e._forward(ref[:2])
                u, v = ref[0][1][0], ref[1][1][0]
                margins = (z[:, 0, u] - z[:, 0, v]).double()
                return torch.logsumexp(
                    torch.stack([margins.new_zeros(()), -margins[0], margins[1]]), 0
                ).item()

        eps = 5e-4
        actual = (at(-eps) - at(eps)) / (2 * eps)
        assert actual == pytest.approx(float(g @ direction), rel=0.02, abs=1e-4)
        e.fold.restore(start)


def test_forecast_abstention_and_schedule_integrity(tmp_path):
    path, cfg = make(tmp_path)
    with Evolve(path, config=cfg, device="cpu") as e:
        plan = e.plan_corrections(**planning())
        job = plan.job()
        bad = replace(job["guide"], review=lambda _: "blue")
        with pytest.raises(ValueError):
            plan._check(job["questions"], job["discovery_pairs"], bad)
        assert plan.estimate()["score"] == pytest.approx(
            plan.estimate()["gain"] - plan.estimate()["downside"]
        )
        blocked = replace(plan, _effects=((-0.01, 0.01),) * 4)
        with pytest.raises(ValueError, match="net benefit"):
            blocked.job(require_positive=True)
        assert e.work["updates"] == 0


def test_preview_reserves_whole_examples():
    from pathlib import Path
    import runpy

    demo = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/v22/guided.py")
    )
    job, tests, states, labels, answers = demo["make_lesson"](demo["fixture"](), "smol")
    pool, refs = demo["planning_rows"](job, answers, 4)
    assert len(pool) == 24 and len(refs) == 8
    assert not {r["pair"] for r in refs} & {r["pair"] for r in pool}
    with pytest.raises(ValueError):
        demo["planning_rows"](job, answers, 16)


def test_transfer_veto_and_evidence(tmp_path, monkeypatch):
    from test_evolve import fixture_training
    from test_generative import rows
    from origami.evolve import predictive

    path, cfg = make(tmp_path)
    protected = {"paraphrase": panel(40)}
    with Evolve(path, config=cfg, device="cpu") as e:
        args = fixture_training(e, monkeypatch)
        plan = e.plan_corrections(**planning(references=panel(44)))
        args.update(**plan.job(), lessons=rows(36), verify=lambda q, y: True)
        tests = dict(target=rows(28), old=rows(32))
        e.preflight(
            **{k: v for k, v in args.items() if k != "verify"},
            calibration=rows(20),
            tests=tests,
            transfer=protected,
        )
        e.fit(**args)
        with pytest.raises(ValueError, match="same transfer"):
            e.audit(tests)
        arrays = iter([np.ones((2, 2)), np.array([[0.0, 1.0], [1.0, 1.0]])])

        def observed(engine, rows):
            target = np.array([r[1][0] for r in rows]).reshape(-1, 2)
            return next(arrays), target

        monkeypatch.setattr(predictive, "_margins", observed)
        r = e.audit(tests, transfer=protected)
        assert not r["accepted"] and "lost transfer pairs on paraphrase" in r["reasons"]
        assert r["transfer"]["paraphrase"]["ties"] == 1
        validate_report(r)
        bad = copy.deepcopy(r)
        bad["transfer"]["paraphrase"]["readout"]["before"]["missed"] = 1
        with pytest.raises(ValueError):
            validate_report(bad)
        for key in ("lost", "gained", "both", "initial", "ties", "pairs"):
            bad = copy.deepcopy(r)
            bad["transfer"]["paraphrase"][key] = 99
            with pytest.raises(ValueError):
                validate_report(bad)
        with pytest.raises(ValueError, match="blocked"):
            e.export(tmp_path / "failed.safetensors")


def test_transfer_margin_identity_and_bad_inputs(tmp_path):
    from origami.evolve.predictive import transfer_rows, transfer_check

    path, cfg = make(tmp_path)
    with Evolve(path, config=cfg, device="cpu") as e:
        for bad in [
            {},
            {"": panel(40)},
            {"test": panel(40)[:3]},
            {"over": panel(40), "lap": panel(40)},
        ]:
            with pytest.raises(ValueError):
                transfer_rows(e, bad, set())
        with pytest.raises(RuntimeError):
            e.check_transfer({"new": panel(40)})
        first = transfer_check(e, transfer_rows(e, {"new": panel(40)}, set()))
        assert first["new"]["lost"] == first["new"]["gained"] == 0
        assert first["new"]["both"] == first["new"]["initial"]


def test_signal_and_order_offset_identity():
    from origami.evolve.predictive import _choice_profile

    z = np.array([[4.0, -2.0], [-6.0, -4.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    profile = _choice_profile(z)
    assert profile["correct_signal"] == 3
    assert profile["same_choice"] == profile["wrong_both"] == 1
    assert profile["tied_pairs"] == 2
    assert profile["mean_abs_offset"] == pytest.approx(0.9)
    assert profile == _choice_profile(z[:, ::-1])
    z = np.random.default_rng(17).normal(size=(1000, 2))
    s = z.mean(1)
    d = (z[:, 0] - z[:, 1]) * 0.5
    np.testing.assert_allclose(s - np.abs(d), z.min(1), atol=1e-14)
    assert np.array_equal(s > abs(d), (z > 0).all(1))
