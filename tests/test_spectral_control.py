import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")
from origami import SpectralController, SpectralRule, relation_probe
from origami.spectral_control import proposal
from origami.hidden import from_rows


@pytest.mark.parametrize("n", [5, 11, 16])
def test_sparse(n):
    r = torch.Generator().manual_seed(591)
    ids = torch.randperm(n * n, generator=r)
    tr, q = ids[: n * n // 2], ids[n * n // 2 :]
    for y in [torch.randint(n, tr.shape, generator=r), (tr // n + tr % n) % n]:
        v = from_rows(n, tr, y)[0].reshape(-1, n)[q]
        c, idx = v.max(1)
        l, w = relation_probe(n, tr, y, q)
        assert torch.equal(idx, l)
        torch.testing.assert_close(w, c / v.sum(1).clamp_min(1))
    with pytest.raises(ValueError):
        relation_probe(n, tr, y, ids[:1])
    with pytest.raises(ValueError):
        relation_probe(n, tr, y, q[[1, 1]])


def test_modes():
    r = torch.Generator().manual_seed(2)
    w = torch.randn(9, 5, dtype=torch.float64, generator=r, requires_grad=True)
    x = torch.randn(7, 5, dtype=w.dtype, generator=r)

    def loss(d):
        return (x @ d.T).sin().mean()

    (grad,) = torch.autograd.grad(loss(w), w)
    u, s, v = torch.linalg.svd(w.detach(), full_matrices=False)
    g = ((u.T @ grad) * v).sum(1)
    eps = 1e-6
    for j in range(len(s)):
        d = u[:, j : j + 1] @ v[j : j + 1, :]
        torch.testing.assert_close(
            (loss(w + eps * d) - loss(w - eps * d)) / (2 * eps),
            g[j],
            rtol=1e-6,
            atol=1e-9,
        )
    b = proposal(s, None, 0.1, SpectralRule(mode="tail"))
    t = g - b * (b @ g) / (b @ b)
    h = proposal(s, g, 0.1, SpectralRule(steer=eps))
    torch.testing.assert_close(
        g @ ((h - b) / eps), -(s - b).norm() * t.norm(), rtol=1e-5, atol=1e-9
    )
    torch.testing.assert_close(b, proposal(s, g, 0.1, SpectralRule(steer=0)))
    for name in ["aligned", "reverse", "shuffle", "radial"]:
        h = proposal(s, g, 0.1, SpectralRule(mode=name), r)
        assert (h >= 0).all()
        torch.testing.assert_close(h.norm(), b.norm())
    assert torch.equal(proposal(s * 0, g, 0.1, SpectralRule()), s * 0)


def test_hook():
    net = torch.nn.Linear(8, 5)
    x = torch.randn(16, 8)
    ctrl = SpectralController(net, SpectralRule(every=2))
    probe = lambda: net(x).square().mean()
    probe().backward()
    weight = net.weight.detach().clone()
    grad = net.weight.grad.clone()
    bias = net.bias.detach().clone()
    ctrl.after_step(1, 0.01, 0.1)
    assert torch.equal(weight, net.weight)
    with pytest.raises(ValueError):
        ctrl.after_step(2, 0.01, 0.1)
    ctrl.after_step(2, 0.01, 0.1, probe)
    assert ctrl.n == 1 and not torch.equal(weight, net.weight)
    assert torch.equal(net.weight.grad, grad) and torch.equal(net.bias, bias)
    with pytest.raises(ValueError):
        SpectralRule(every=0)
