from dataclasses import FrozenInstanceError
from pathlib import Path
import json
import numpy as np
import pytest
import origami.intrinsic as api
from origami import Continuous, RelationPage
from origami.intrinsic.curve import basis, synthesize, CurveReader
from origami.intrinsic.metric import (
    monotone,
    profile_targets,
    reconstruct,
    surface,
    measure_pairs,
)


def test_integral_and_ridge():
    rng = np.random.default_rng(6)
    t = rng.uniform(size=100)
    p = profile_targets(t)
    assert np.allclose(p.mean(1), t) and np.allclose(monotone(p), p)
    x = rng.normal(size=(100, 20))
    c = np.linalg.solve(x.T @ x + np.eye(20), x.T @ np.c_[t, p])
    assert np.allclose(c[:, 0], c[:, 1:].mean(1))
    assert np.allclose(
        monotone(np.array([[2.0, -0.5, 0.5, 0.9, -1]])), [[1, 0.3, 0.3, 0.3, 0]]
    )
    with pytest.raises(ValueError):
        profile_targets(np.array([np.nan]))
    with pytest.raises(ValueError):
        monotone(np.array([[np.inf]]))


def test_knots():
    knots = np.zeros((2, 10, 2048), "f")
    for i in range(10):
        knots[:, i, i] = 1
    v = np.array([[0.3, 0.75], [0.3, 0.2], [0.0, 1.0]])
    d = synthesize(v, knots)
    assert np.allclose(d[:, 0, :10] @ np.arange(10), 9 * v[:, 0])
    assert np.array_equal(d[0, 0], d[1, 0]) and np.allclose(d[2, 1, 9], 1)
    assert np.allclose(basis(v).sum(-1), 1)
    assert np.max(np.linalg.norm(d, axis=-1)) <= 1
    with pytest.raises(ValueError):
        synthesize(v, 2 * knots)


@pytest.mark.parametrize("v", [[1, 2], [[1.01, 0.5]], [[np.nan, 1]], [[0]]])
def test_bad_input(v):
    with pytest.raises(ValueError):
        basis(v)


def test_symmetry():
    class Streams:
        def _streams(self, strings):
            return np.array(
                [np.random.default_rng(ord(s)).normal(size=(15, 6)) for s in strings]
            )

    a, b = measure_pairs(Streams(), [("a", "b"), ("b", "a")])
    assert np.allclose(a, b)
    assert surface("one 2", "ten") == surface("ten", "one 2")
    with pytest.raises(ValueError):
        measure_pairs(Streams(), ["ab"])


def test_page_and_guard():
    p = RelationPage("a", (0.5, 0.5), ((0.5,) * 16,) * 2, 9, 0.1)
    with pytest.raises(FrozenInstanceError):
        p.values = (0, 1)
    with pytest.raises(ValueError):
        RelationPage("a", (0.2, 0.3), p.curves, 1, 0.0)
    r = Continuous.__new__(Continuous)
    r._id = "b"
    r._r = None
    with pytest.raises(ValueError):
        r.ask(p, "Is B higher?")
    r._id = "a"
    with pytest.raises(RuntimeError):
        r.ask(p, "Is B higher?")
    with pytest.raises(ValueError):
        r.ask(p)
    with pytest.raises(ValueError):
        r.ask(p, "Is B higher?", mode="rule")
    with pytest.raises(ValueError):
        CurveReader.__new__(CurveReader).query("<|endoftext|>")


@pytest.mark.parametrize("m", ["smol", "lfm"])
@pytest.mark.skipif(not __import__("os").getenv("ORIGAMI_PROFILE_DIR"), reason="optional RC1 calibration pack")
def test_package(m):
    with np.load(
        Path(__import__("os").environ["ORIGAMI_PROFILE_DIR"]) / f"{m}_continuous.npz",
        allow_pickle=False,
    ) as f:
        assert int(f["version"]) == 21 and len(str(f["fingerprint"])) == 64
        score, p = reconstruct(np.zeros((2, 35)), json.loads(str(f["model"])))
        assert np.isfinite(score).all() and np.all(np.diff(p) <= 0)
        for key in ["mixed", "local"]:
            d = synthesize([score], f[key])
            assert d.shape == (1, 2, 2048)
