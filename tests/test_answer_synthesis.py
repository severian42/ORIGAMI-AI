from origami.inquiry.answer_synthesis import map_messages, pool, donor
from origami.inquiry.autonomous_graph import unit
import numpy as np
import pytest


def test_transport_independent_coordinate_check():
    rng = np.random.default_rng(50)
    p = {"h": rng.normal(size=(3, 6, 2, 8, 11))}
    params = dict(
        W=rng.normal(size=(11, 4, 4)),
        size=np.arange(4) + 0.5,
        center=rng.normal(size=(4, 8, 11)),
    )
    result = map_messages(p, params)
    x = (p["h"][:, 1:5, 0] - params["center"]) / params["size"][None, :, None, None]
    y = np.empty_like(x)
    for d in range(11):
        for i in range(3):
            y[i, :, :, d] = params["W"][d].T @ x[i, :, :, d]
    np.testing.assert_allclose(unit(y), result["learned"], atol=1e-6)
    np.testing.assert_allclose(unit(x), result["raw"], atol=1e-6)


def test_differential_rejects_common_component():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(10, 8, 16))
    v = rng.random(size=(10, 8))
    shift = rng.normal(size=(10, 1, 16))
    z = pool(x, v, "contrast")
    np.testing.assert_allclose(z, pool(x + shift, v, "contrast"), atol=2e-6)
    np.testing.assert_allclose(-z, pool(x, 1 - v, "contrast"), atol=2e-6)
    assert np.linalg.norm(pool(x, v, "positive") - pool(x + shift, v, "positive")) > 1
    assert not np.any(pool(x, np.ones_like(v) * 0.5, "contrast"))
    with pytest.raises(ValueError):
        pool(x, v, "oracle")


def test_permutation_equivariance():
    rng = np.random.default_rng(52)
    x = unit(rng.normal(size=(6, 8, 12)))
    v = rng.random(size=(6, 8))
    idx = rng.permutation(8)
    for kind in ["contrast", "positive"]:
        np.testing.assert_allclose(
            pool(x, v, kind), pool(x[:, idx], v[:, idx], kind), atol=2e-6
        )
    sim = x @ x.swapaxes(1, 2)
    for mode in ("medoid", "peak"):
        base = donor(v, sim, mode)
        permuted = donor(v[:, idx], sim[:, idx][:, :, idx], mode)
        assert np.array_equal(base, idx[permuted])
