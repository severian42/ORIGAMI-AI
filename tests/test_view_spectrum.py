import numpy as np
import pytest
from origami.view_spectrum import neighbors, targets, rebalance


def test_holdout():
    rng = np.random.default_rng(46)
    x = rng.normal(size=(32, 2, 12))
    y = rng.integers(4, size=len(x))
    v = neighbors(x, y)
    for i in range(len(x)):
        z = y.copy()
        z[i] = (z[i] + 1) % 4
        np.testing.assert_array_equal(v[i], neighbors(x, z)[i])
    for kind in ("joint", "mean", "sharp", "perm", "single"):
        t = targets(v, y, kind)
        np.testing.assert_allclose(t.sum(1), 1, atol=2e-7)
        np.testing.assert_allclose(targets(v, y, kind, 1.0), np.eye(4)[y])
    np.testing.assert_allclose(targets(v, y), targets(v[:, ::-1], y))
    np.testing.assert_allclose(
        targets(v[:, [0, 0]], y), targets(v[:, [0, 0]], y, "sharp")
    )
    with pytest.raises(ValueError):
        neighbors(x, y, k=32)


def test_product_and_orthogonal_alignment():
    tr = lambda a: a.transpose(0, 2, 1)
    rng = np.random.default_rng(725)
    for i in range(30):
        a = rng.normal(size=(3, 45, 8))
        b = rng.normal(size=(3, 8, 55)) * 10 ** rng.uniform(-3, 1)
        p, q = rebalance(tr(a) @ a, b @ tr(b))
        u, v = rebalance(tr(a) @ a, b @ tr(b), False)
        np.testing.assert_allclose(a @ p @ q @ b, a @ b, atol=1.0e-9)
        np.testing.assert_allclose(tr(a @ p) @ (a @ p), (q @ b) @ tr(q @ b), atol=1e-8)
        cost = lambda A, B: np.sum((a @ A - a) ** 2) + np.sum((B @ b - b) ** 2)
        assert cost(p, q) <= cost(u, v) + 1.0e-8
        p2, q2 = rebalance(tr(a @ p) @ (a @ p), (q @ b) @ tr(q @ b))
        np.testing.assert_allclose(p2, np.broadcast_to(np.eye(8), p.shape), atol=1.0e-8)
