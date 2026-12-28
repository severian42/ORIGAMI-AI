import numpy as np
import pytest
from origami.active_inquiry import (
    allocate,
    center,
    contrast,
    cube,
    decide,
    fit_links,
    match,
    public_features,
    queries,
    value,
)


def test_hidden_sign_and_main_effects():
    rng = np.random.default_rng(24)
    s = rng.choice([-1, 1], (9, 4, 4, 2))
    x = rng.normal(size=(9, 1, 4, 2))
    y = rng.normal(size=(9, 4, 1, 2))
    np.testing.assert_allclose(center(s + x + y), center(s), atol=1e-12)
    np.testing.assert_allclose(contrast(cube(s + x + y))[..., 3], center(s), atol=1e-12)
    np.testing.assert_allclose(center(x + y), 0, atol=1e-12)


def test_action_can_override_link():
    p = np.broadcast_to([0.65, 0.3, 0.04, 0.01], (2, 4, 4))
    pred = np.zeros((*p.shape, 2))
    pred[:, :, 1, 1] = 0.8
    q = allocate(value(pred, p, "joint"), 2)
    assert (q[:, :2] == 1).all() and (q[:, 2:] == -1).all()
    seen = []

    def ask(rows, slots):
        seen.extend(zip(rows, slots))
        return slots + 10

    a = decide(np.zeros_like(q), q, ask)
    assert seen == [(0, 1), (1, 1), (4, 1), (5, 1)] and a.sum() == 44
    with pytest.raises(ValueError):
        allocate(p, 5)
    with pytest.raises(ValueError):
        decide(a, q + 5, ask)


def test_link_recovery_and_permutation():
    rng = np.random.default_rng(31)
    n = 64
    link = np.stack([rng.permutation(4) for _ in range(n)])
    z = rng.normal(size=(n, 4, 4, 3))
    z[..., 0] = (
        np.eye(4)[link] * 2 + rng.normal(size=(n, 1, 4)) + rng.normal(size=(n, 4, 1))
    )
    from importlib.util import find_spec

    if find_spec("scipy") is None:
        with pytest.raises(ImportError, match="origami-local"):
            fit_links(z, link)
        return
    w = fit_links(z, link)
    v, p = queries(z, z, w, "orig")
    np.testing.assert_array_equal(p.argmax(2), link)
    np.testing.assert_allclose(match(z @ w, "literal"), p, atol=1e-10)
    a = [3, 0, 2, 1]
    v1, p1 = queries(z[:, :, a], z[:, :, a], w, "orig")
    np.testing.assert_allclose(v[:, :, a], v1, atol=1e-6)
    np.testing.assert_allclose(p[:, :, a], p1, atol=1e-10)


def test_features_only_six_tokens():
    rng = np.random.default_rng(10)
    r = lambda *dims: rng.normal(size=(4, 4, 4, *dims))
    a = np.ones((4, 4, 9), int)
    df = np.ones((4, 4, 6), int)
    call = lambda doc: public_features(
        r(), r(), r(8), a, doc, r(), r(4), a[:, :, 0], r(), r(), r()
    )
    z, b = call(df)
    assert np.isfinite(z).all() and np.isfinite(b).all()
    with pytest.raises(ValueError):
        call(a)
