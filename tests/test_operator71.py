"""Check recovery, counterfactuals and operator lifecycle independent of benchmark scores."""

import numpy as np
import pytest

from origami import LatentComposer, RelationalOperator
from origami.evolve.operator71 import _fit, _predict, _pad


def test_hidden_bilinear_recovery_and_task_swap():
    rng = np.random.default_rng(717)
    x, z = [rng.normal(size=(1500, 7)) / 4 for _ in range(2)]
    left, right = [np.linalg.qr(rng.normal(size=(7, 7)))[0] for _ in range(2)]
    signals = []
    for i in (0, 1):
        y = np.outer((x @ left[:, i]) * (z @ right[:, i]), np.ones(7))
        fit, report = _fit(x[:1200], z[:1200], y[:1200], rank=1, ridge=1e-4)
        assert report["rank"] == [1, 1]
        pred = _predict(fit, x[1200:], z[1200:])
        base = _predict(fit, x[1200:], z[1200:], False)
        assert np.mean((pred - y[1200:]) ** 2) < 0.1 * np.mean((base - y[1200:]) ** 2)
        signals.append(pred)
    assert np.corrcoef(signals[0][:, 0], signals[1][:, 0])[0, 1] ** 2 < 0.1


def test_balanced_reversal_preserves_main_effect_and_coordinates():
    rng = np.random.default_rng(719)
    x, z = np.meshgrid(np.array([-1.0, 1.0]), np.array([-1.0, 1.0]))
    x, z = [np.outer(np.tile(a.flatten(), 4), [1.0, 0.0, 0.0]) for a in (x, z)]
    y = x * z + 0.2 * x
    fit, _ = _fit(x, z, y, rank=1, ridge=1e-6)
    q = _predict(fit, x, z)
    np.testing.assert_allclose(q, y, atol=1e-5)
    np.testing.assert_allclose(_predict(fit, x, z, False), 0.2 * x, atol=1e-5)
    a, b = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
    rotated, _ = _fit(x @ a, z @ b, y, rank=1, ridge=1e-6)
    np.testing.assert_allclose(_predict(rotated, x @ a, z @ b), q, atol=1e-6)


def test_reject_invalid_or_undefined():
    x = np.eye(9)
    for args in [(x, x, x * 0), (x[:6], x, x), (x, x * 0, x), (x, x, x * np.nan)]:
        with pytest.raises(ValueError):
            _fit(*args)
    with pytest.raises(ValueError):
        _pad(x * 0, 16)
    for opts in [dict(ridge=0), dict(shrink=-1), dict(rank=10), dict(rank=True)]:
        with pytest.raises(ValueError):
            _fit(x, x, x, **opts)


def test_lifecycle_and_rollback(tmp_path):
    from test_generative import tiny

    dest = tmp_path / "operator.safetensors"
    with LatentComposer(tiny(tmp_path), backend="hf", device="cpu") as m:
        pairs = [("red " + str(i), "blue " + str(i)) for i in range(10)]
        for name in ["task", "context", "result"]:
            m.fit(name, pairs, verify=lambda a, b: (a, b) in pairs)
        op = RelationalOperator(m, "task", "context", "result")
        data = [
            ("red " + str(i), "blue " + str(j), ["red 1", "blue 8"][(i + j) % 2])
            for i in range(4)
            for j in range(4)
        ]
        a, b, _ = data[0]
        with pytest.raises(RuntimeError):
            op.predict(a, b)
        good = lambda x, y, z: (x, y, z) in data
        op.fit(data, verify=good, rank=2)
        v = op.predict(a, b)
        with pytest.raises(ValueError):
            op.fit(data, verify=lambda *t: False)
        with pytest.raises(ValueError):
            op.fit(data + data, verify=good)
        with pytest.raises(ValueError):
            op.fit(data, verify=good, aligned=True)
        np.testing.assert_array_equal(v, op.predict(a, b))
        names = dict(red="red 1", blue="blue 8")
        assert op.compose(a, b, names)["action"] == "abstain"
        assert op.match(a, b, names, min_gap=3)["action"] == "abstain"
        assert op.match(a, b, dict(red="red 1", blue="red 1"))["action"] == "abstain"
        digest = op.save(dest)
        with pytest.raises(FileExistsError):
            op.save(dest)
        op2 = RelationalOperator(m, "task", "context", "result")
        assert op2.load(dest) == digest
        np.testing.assert_array_equal(op2.predict(a, b), v)
        with pytest.raises(ValueError):
            RelationalOperator(m, "context", "task", "result").load(dest)
        m._sites = (0,)
        assert op2.compose(a, b, names)["trace"]["sites"] == [0]
        buf = bytearray(dest.read_bytes())
        buf[-1] ^= 1
        dest.write_bytes(buf)
        with pytest.raises(ValueError):
            op2.load(dest)
        np.testing.assert_array_equal(op2.predict(a, b), v)
        m.remove("context")
        with pytest.raises(ValueError):
            op.predict(a, b)
    with pytest.raises(RuntimeError):
        op.predict(a, b)


def test_pure_main_effect_needs_no_interaction_and_shared_views_are_optional():
    a, b = np.meshgrid([-1.0, 1.0], [-1.0, 1.0])
    x, z = [np.outer(np.tile(v.flatten(), 5), [1.0, 0.0, 0.0]) for v in (a, b)]
    state, info = _fit(x, z, x, rank=2, refine=3, ridge=1e-6)
    assert info["rank"] == [0, 0]
    np.testing.assert_allclose(_predict(state, x, z), x, atol=1e-5)
    state, info = _fit(x, z, x * z, rank=2, aligned=True, refine=3, ridge=1e-6)
    np.testing.assert_allclose(_predict(state, x, z), x * z, atol=1e-5)
    with pytest.raises(ValueError):
        _fit(x, z, x, refine=7)
