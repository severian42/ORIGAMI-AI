"""Check the geometry independently of test-set outcomes."""

import pytest

torch = pytest.importorskip("torch")
from origami.relational import Transport, supervise, tangent, parallel, retract, move


def test_geodesic_isometry_and_projection_error():
    rng = torch.Generator().manual_seed(129)
    u, v, w = torch.nn.functional.normalize(
        torch.rand(3, 128, 15, dtype=torch.double, generator=rng), dim=-1
    )
    t = tangent(u, v)
    pt = parallel(u, w, t)
    torch.testing.assert_close(retract(u, t), v.square(), atol=1e-12, rtol=1e-10)
    torch.testing.assert_close((pt * w).sum(-1), torch.zeros(128, dtype=torch.double))
    torch.testing.assert_close(pt.norm(dim=-1), t.norm(dim=-1))
    torch.testing.assert_close(parallel(w, u, pt), t)
    proj = t - w * (t * w).sum(-1, keepdim=True)
    d = (u * w).sum(-1)
    error = (t * w).sum(-1).abs() * ((1 - d) / (1 + d)).sqrt()
    torch.testing.assert_close((pt - proj).norm(dim=-1), error)
    assert torch.all(error <= (1 - d) * t.norm(dim=-1) + 1e-14)


def fixture():
    rng = torch.Generator().manual_seed(15)

    def x(*size):
        return torch.randn(*size, generator=rng, dtype=torch.float64)

    return (
        x(9, 10),
        x(9, 6).softmax(1),
        x(20, 10),
        x(20, 3).softmax(1),
        x(6, 3).softmax(1),
    )


def test_anonymous_labels_and_neighbors():
    a, y, b, z, r = fixture()
    gold = supervise(a, y, b, z, r)
    order = torch.randperm(20)
    classes = torch.randperm(6)
    cue = torch.randperm(3)
    permuted = supervise(
        a, y[:, classes], b[order], z[order][:, cue], r[classes][:, cue]
    )
    torch.testing.assert_close(gold[order][:, classes], permuted)
    for m in [
        "self",
        "local",
        "flat",
        "diffuse",
        "sphere",
        "reverse",
        "rewire",
        "shuffle",
        "project",
    ]:
        q = supervise(a, y, b, z, r, mode=m)
        torch.testing.assert_close(q.sum(-1), torch.ones(20, dtype=q.dtype))
        assert torch.isfinite(q).all() and q.min() >= 0


def test_uninformative_cues_and_zero_strength():
    a, y, b, z, r = fixture()
    null = torch.ones_like(r) / 3
    torch.testing.assert_close(
        supervise(a, y, b, z, null), supervise(a, y, b, z, null, mode="self")
    )
    torch.testing.assert_close(
        supervise(a, y, b, z, r, cfg=Transport(strength=0)),
        supervise(a, y, b, z, r, mode="local"),
    )
    with pytest.raises(ValueError):
        supervise(a, y, b, z, r * 0)
    with pytest.raises(ValueError):
        supervise(a, y, b, z, r, cfg=Transport(neighbors=0))


def test_no_direct_return_of_own_message():
    _, p, _, _, _ = fixture()
    q = p.roll(1, 1)
    idx = (torch.arange(len(p))[:, None] + 1) % len(p)
    weights = torch.ones_like(idx, dtype=p.dtype)
    ref = move(p, q, idx, weights, "sphere", 0.7)
    q[2] = q[2].roll(1)
    moved = move(p, q, idx, weights, "sphere", 0.7)
    assert (moved[1] - ref[1]).abs().max() > 1e-6
    torch.testing.assert_close(moved[2:], ref[2:])
