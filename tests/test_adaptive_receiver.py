import numpy as np
import pytest
from origami.adaptive_receiver import centered, profile, choose, learner


def test_mixed_response():
    rng = np.random.default_rng(88)
    a = rng.normal(size=(12, 4, 4, 4, 3))
    p = np.eye(4)[rng.permutation(4)][None, :, :].repeat(12, axis=0)
    row = rng.normal(size=(12, 4, 1, 4, 3))
    col = rng.normal(size=(12, 1, 4, 4, 3))
    np.testing.assert_allclose(centered(a), centered(a + row + col), atol=1.0e-12)
    raw, rel = profile(a, p)
    for i in range(48):
        b, k = divmod(i, 4)
        j = p[b, k].argmax()
        np.testing.assert_array_equal(raw[i, :3], a[b, k, j, k])
        v = centered(a)[b, k, j, k].copy()
        v[:2] -= v[2]
        np.testing.assert_allclose(v, rel[i, -3:], atol=1.0e-12)


def test_policy_validation():
    assert choose(np.ones((3, 3))).tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        choose(np.array([[np.nan, 0, 0]]))


def test_gate_recovers_known_utility():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(271)
    z = rng.normal(size=(1700, 40))
    y = np.eye(3)[z[:, :3].argmax(1)]
    for k in ["logit", "pair", "cross4"]:
        g = learner(k, 0.1, 29).fit(z[:1200], y[:1200])
        pred = g.predict(z[1200:])
        assert (choose(pred) == y[1200:].argmax(1)).mean() > 0.86


def test_numpy_policy():
    pytest.importorskip("sklearn")
    from origami.receiver_policy import route, export_coefficients

    rng = np.random.default_rng(2617)
    x = rng.normal(size=(700, 40))
    y = (rng.random((700, 3)) < 0.35).astype(float)
    for kind in ("pair", "cross4"):
        model = learner(kind, 0.02, 297).fit(x, y)
        params = export_coefficients(model, 0.0)
        v, j = route(params, x)
        np.testing.assert_allclose(v, model.predict(x), atol=1.0e-11)
        p, i = route(params, x, np.full((len(x), 4), 10))
        np.testing.assert_equal(i, 2)
        np.testing.assert_allclose(p[:, 2], v.mean(1))
