import numpy as np
import pytest
from origami.language_memory import match, weights, combine


def test_joint_matching():
    rng = np.random.default_rng(971)
    s = rng.normal(size=(12, 4, 4))
    p = match(s)
    np.testing.assert_allclose(p, match(s, "literal"), atol=1e-13)
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(p.sum(2), 1)
    np.testing.assert_allclose(
        p,
        match(s + rng.normal(size=(12, 1, 4)) + rng.normal(size=(12, 4, 1))),
        atol=1e-13,
    )
    with pytest.raises(ValueError):
        match(np.zeros((4, 4)))


def test_elimination_witness():
    a = np.zeros((1, 4, 4))
    a[0, 1:, 1:] = np.eye(3) * 20
    b = a[:, :, [1, 0, 2, 3]]
    assert match(a)[0, 0, 0] > 0.999
    assert match(b)[0, 0, 0] < 0.001
    np.testing.assert_array_equal(match(a, "local")[:, 0], match(b, "local")[:, 0])


def test_transposition_and_removal():
    rng = np.random.default_rng(65)
    h = rng.normal(size=(3, 4, 4, 10))
    s = rng.normal(size=(3, 4, 4))
    x = combine(h, weights(match(s), 1.8), 1.0)
    shift = rng.normal(size=(3, 1, 4, 10))
    shift -= shift.mean(2, keepdims=True)
    np.testing.assert_allclose(
        combine(h + shift, weights(match(s), 1.8), 1.0), x, atol=1e-6
    )
    p = [1, 3, 2, 0]
    np.testing.assert_allclose(
        combine(h[:, :, p], weights(match(s[:, :, p]), 1.8), 1.0), x, atol=1e-6
    )
