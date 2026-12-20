import numpy as np
import pytest

torch = pytest.importorskip("torch")
from origami.tangent import polar_ns, retract, tangent_step_
from origami.transition_clock import agreement, fit_clock, predict_clock


@pytest.mark.parametrize("shape", [(15, 8), (8, 15), (12, 12)])
def test_polar_formula(shape):
    w = torch.randn(
        *shape, generator=torch.Generator().manual_seed(45), dtype=torch.float64
    )
    u, s, v = torch.linalg.svd(w, full_matrices=False)
    z = s / s.norm()
    for i in range(5):
        z = z * (1.5 - 0.5 * z.square())
    p = polar_ns(w)
    torch.testing.assert_close(p, (u * z) @ v, rtol=1e-11, atol=1e-12)
    d = p - w * ((p * w).sum() / w.square().sum())
    assert abs((d * w).sum()) < 1e-11
    assert (w - 0.1 * d).norm() > w.norm()
    a = retract(w, p, 0.01)
    torch.testing.assert_close(a.norm(), w.norm())
    assert torch.linalg.svdvals(a).sum() < s.sum()
    torch.testing.assert_close(polar_ns(w.T).T, p)
    torch.testing.assert_close(retract(2 * w, polar_ns(2 * w), 0.01), 2 * a)


def test_no_svd(monkeypatch):
    def reject(*args, **kw):
        raise AssertionError("Unexpected SVD")

    monkeypatch.setattr(torch.linalg, "svd", reject)
    monkeypatch.setattr(torch.linalg, "svdvals", reject)
    for w in [
        torch.zeros(12, 20),
        torch.eye(16),
        torch.randn(45, 23),
        torch.diag(torch.tensor([1.0, 0.1, 0.0])),
    ]:
        old = w.clone()
        tangent_step_(w, 0.3)
        assert torch.isfinite(w).all()
        torch.testing.assert_close(w.norm(), old.norm())
    with pytest.raises(ValueError):
        polar_ns(w, 0)
    with pytest.raises(ValueError):
        tangent_step_(w, -1.0)


def test_relabel_and_orthogonal_invariance():
    gen = torch.Generator().manual_seed(20)
    n = 11
    x = torch.randperm(n * n, generator=gen)[:86]
    a, b = x // n, x % n
    y = (a + b) % n
    w = [torch.randn(n, 6, dtype=torch.double, generator=gen) for _ in range(3)]
    corr = agreement(n, x, y, *w)
    rel = [torch.randperm(n, generator=gen) for _ in w]
    z = [
        torch.linalg.qr(torch.randn(6, 6, dtype=torch.double, generator=gen)).Q
        for _ in w
    ]
    q = [((k @ r) + 2)[p.argsort()] for k, r, p in zip(w, z, rel)]
    np.testing.assert_allclose(
        agreement(n, rel[0][a] * n + rel[1][b], rel[2][y], *q), corr, atol=1e-11
    )
    rad = torch.arange(n, dtype=torch.float64) * 2 * np.pi / n
    circle = torch.stack([rad.cos(), rad.sin()], 1)
    np.testing.assert_allclose(
        agreement(n, x, y, circle, circle, circle), [1] * 3, atol=1e-11
    )


def test_predict_constant():
    model = fit_clock([[1], [1]], [[[0.3, 0.6]], [[0.5, 0.8]]])
    np.testing.assert_allclose(predict_clock(model, [1]), [[0.4, 0.7]])


def test_sign_guard():
    from origami.safe_tangent import bounded_step_

    w = torch.diag(torch.tensor([1.0, 0.01, 0.001, 0.0001], dtype=torch.float64))
    old = torch.linalg.svdvals(w)
    assert (retract(w, polar_ns(w), 0.3).diag() < 0).any()
    bounded_step_(w, 0.3)
    assert (w.diag() > 0).all()
    torch.testing.assert_close(w.norm(), old.norm())
    assert w.diag().sum() < old.sum()
    for seed in range(8):
        mat = torch.randn(
            14, 23, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
        )
        u, s, v = torch.linalg.svd(mat, full_matrices=False)
        bounded_step_(mat, 1.5)
        q = ((u.T @ mat) * v).sum(1)
        assert (q > 0).all() and ((q**2).cumsum(0) >= (s**2).cumsum(0) - 1.0e-10).all()
        torch.testing.assert_close(mat.norm(), s.norm())
