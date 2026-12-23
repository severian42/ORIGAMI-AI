"""Offset control is opt-in and must work on the same model on both backends."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from origami import Evolve, EvolveConfig
from origami.evolve import validate_report
from origami.evolve.signal import components, verify_endpoints
from origami.learning.generative import encode_rows


def test_domain_and_endpoints():
    cfg = EvolveConfig(candidates=0, rehearsal="paired", batch=4)
    assert cfg.interference == 0
    for value in (-0.1, 2.1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            replace(cfg, interference=value)
    for invalid in (
        dict(candidates=2),
        dict(rehearsal="uniform"),
        dict(rehearsal="legacy"),
    ):
        with pytest.raises(ValueError):
            replace(cfg, interference=0.5, **invalid)

    class Tokens:
        def encode(self, text, add_special_tokens=False):
            return list(map(ord, text))

        def decode(self, ids):
            return chr(ids[0])

    def check(a, b):
        verify_endpoints(
            Tokens(), [[(None, list(map(ord, x)), x, None) for x in (a, b)]]
        )

    check("A", "B")
    for a, b in [("A", "A"), ("yes", "no"), ("A", "BB")]:
        with pytest.raises(ValueError):
            check(a, b)


def test_margin_identity_gradient_and_symmetry():
    torch = pytest.importorskip("torch")
    a = torch.tensor([6.0, -2.0, 1000.0], requires_grad=True)
    b = torch.tensor([-2.0, 6.0, -1000.0], requires_grad=True)
    x, c, s, d = components(a, b, "hf")
    torch.testing.assert_close(s - d, torch.minimum(a, b).mean())
    for first, second in zip((x, c, s, d), components(b, a, "hf")):
        assert torch.isfinite(first)
        torch.testing.assert_close(first, second)
    ga, gb = torch.autograd.grad(c, (a, b))
    torch.testing.assert_close(ga, -gb)
    assert ga[0] > 0 and ga[1] < 0
    ua, ub = torch.autograd.grad(x, (a, b))
    torch.testing.assert_close(ua, ub)
    assert (ua < 0).all()
    same, zero, _, _ = components((a + b) / 2, (a + b) / 2, "hf")
    torch.testing.assert_close(same, x)
    assert zero.item() == 0 and c > 0


def test_fit_report_and_unverified_pairs(tmp_path, monkeypatch):
    from test_evolve import fixture_training
    from test_generative import rows
    from test_predictive_learning import make, panel, planning

    path, cfg = make(tmp_path)
    cfg = replace(cfg, interference=0.4)
    with Evolve(path, config=cfg, device="cpu") as e:
        job = fixture_training(e, monkeypatch)
        tests = dict(target=rows(28), old=rows(32))
        with pytest.raises(ValueError, match="single|distinct"):
            e.preflight(
                questions=job["questions"],
                anchors=job["anchors"],
                validation=job["validation"],
                tests=tests,
                lessons=rows(36),
                calibration=rows(20),
            )
        assert e.work["updates"] == 0
        plan = e.plan_corrections(**planning(references=panel(44)))
        job.update(**plan.job(), lessons=panel(36), verify=lambda q, y: True)
        e.fit(**job)
        report = e.audit(tests)
        validate_report(report)
        m = report["rounds"][0]["training"]["preservation"]
        assert m["weaker"] == pytest.approx(m["signal"] - m["offset"])
        for k, v in [
            ("weaker", m["weaker"] + 1),
            ("signal", float("nan")),
            ("regularizer", -1),
            ("offset", -1),
        ]:
            bad = copy.deepcopy(report)
            bad["rounds"][0]["training"]["preservation"][k] = v
            with pytest.raises(ValueError):
                validate_report(bad)


def test_signal_metal_step_and_planner(tmp_path):
    from test_apple_evolve import metal
    from test_predictive_learning import make, panel, planning

    metal()
    path, cfg = make(tmp_path)
    cfg = replace(cfg, interference=0.4)
    with (
        Evolve(path, config=cfg, device="cpu") as pt,
        Evolve(path, config=cfg, backend="mlx") as ml,
    ):
        ml.fold.restore({k: v.numpy() for k, v in pt.fold.snapshot().items()})
        p, q = [m.plan_corrections(**planning()) for m in (pt, ml)]
        for a, b in zip(p.forecasts, q.forecasts):
            assert a.gain == pytest.approx(b.gain, abs=2e-5, rel=0.015)
        metrics = []
        for m in (pt, ml):
            z = encode_rows(m.tok, panel(36), set(), m.cfg, 4)
            old = m._teacher([z[:2]])[0]
            opt = m._optimizer()
            metrics.append([m._step(z, z[:2], old, None, 2, opt) for _ in range(2)])
        np.testing.assert_allclose(*metrics, atol=2e-5)
        from origami.evolve.predictive import transfer_check, transfer_rows

        left, right = [
            transfer_check(e, transfer_rows(e, {"test": panel(16)}, set()))
            for e in (pt, ml)
        ]
        assert left["test"]["readout"] == right["test"]["readout"]
        for k, v in pt.fold.snapshot().items():
            np.testing.assert_allclose(v.numpy(), ml.fold.snapshot()[k], atol=3e-5)


def test_missing_readout_when_pair_is_ranked_correctly():
    from origami.evolve.predictive import _readout

    gold = np.array([[2, 3], [3, 2], [2, 3], [3, 2]])
    emitted = np.array([[8, 3], [3, 2], [3, 2], [7, 9]])
    margin = np.array([[1, 2], [3, 2], [-1, -1], [2, 1]])
    hit, stats = _readout(gold, margin, emitted)
    assert hit.tolist() == [False, True, False, False]
    assert stats == dict(both=1, outside=3, missed=2)
