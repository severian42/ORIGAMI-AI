import numpy as np
import pytest
from origami.reliability import Reliability, observe, outcomes, fit_path


def test_alignment_and_selection():
    rng = np.random.default_rng(92)
    l = rng.normal(7, 1, (7, 96))
    h = l < 6
    e = observe(l, h, 0, 40, [3])
    assert e.nominee not in [0, 3]
    k = observe(l + rng.normal(size=96), h, 0, 40, [3])
    j = observe(l, h, 0, 40, [3], shuffle_seed=45)
    for a, b in zip(e.features("paired"), k.features("paired")):
        np.testing.assert_allclose(a, b, atol=1e-11)
    for a, b in zip(e.features("ordinary"), j.features("ordinary")):
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(e.confirm, j.confirm)
    l[e.nominee + 1, 40:] += 100
    assert observe(l, h, 0, 40, [3]).nominee == e.nominee
    with pytest.raises(ValueError):
        observe(l, h, 0, 0)


def test_sign_and_retention():
    l = np.broadcast_to(np.array([[2], [1.98], [1.98], [2.04]]), (4, 256))
    h = np.ones_like(l)
    h[1, :2] = 0
    h[2, :3] = 0
    np.testing.assert_allclose(
        outcomes(l, h, 0),
        [[0, 0, 0], [0.02, 1, -2 / 256], [0.02, 0, -3 / 256], [-0.04, 0, 0]],
    )


def test_hidden_product_recovers_and_breaks():
    rng = np.random.default_rng(402)
    x, z = rng.choice([-1, 1], (2, 2400, 6)).astype(float)
    g = x[:, 1] * z[:, 3]
    y = np.column_stack([g * 0.05, (g + 1) / 2, g * 0.01])

    def brier(rank, wrong):
        v = z[rng.permutation(len(z))] if wrong else z
        f = np.zeros((len(x), 1)), x, v
        model = next(
            fit_path(
                tuple(a[:1800] for a in f),
                y[:1800],
                mode="paired",
                rank=rank,
                shrink=0.1,
                penalties=[0.01],
            )
        )
        pred = Reliability.loads(model.dumps()).predict(tuple(a[1800:] for a in f))
        return np.mean((pred[:, 1] - y[1800:, 1]) ** 2)

    assert brier(1, False) < 0.01
    assert brier(-1, False) < 0.01
    assert brier(0, False) > 0.20
    assert brier(1, True) > 0.20
