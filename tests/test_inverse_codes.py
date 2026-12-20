import numpy as np
import pytest
from origami.inverse_codes import inverse, gram, stable_targets


def test_posterior_against_direct_enumeration():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.35, 0.65]])
    y = np.array([1, 1, 0])
    a = inverse(p, y, noise=0.2, collision_prior=0.5)
    joint = np.zeros_like(p)
    for code in a.maps:
        for labels in np.ndindex(*(2,) * 3):
            weight = np.prod(
                [
                    p[i, j] * (0.8 if code[j] == y[i] else 0.2)
                    for i, j in enumerate(labels)
                ]
            )
            for i, j in enumerate(labels):
                joint[i, j] += weight
    np.testing.assert_allclose(a.targets, joint / joint.sum(1, keepdims=True))
    with pytest.raises(ValueError):
        inverse(p, y + 2)


def test_collision_recovery_and_permutation():
    y = np.tile(np.arange(3), 20)
    x = np.eye(3)[y] * 0.85 + 0.05
    obs = np.array([2, 2, 1])[y]
    r = inverse(x, obs)
    assert r.collision > 0.99
    assert (r.targets.argmax(1) == y).all()
    s = inverse(x, (obs + 1) % 3)
    np.testing.assert_allclose(r.targets, s.targets)
    assert inverse(x, obs, collision_prior=0.0).collision == 0


def test_ladder():
    y = np.tile(np.arange(3), 15)
    x = np.stack([np.eye(3)[y], np.eye(3)[y]], 1)
    v = gram(x)
    p, d = stable_targets(v, y[-9:], (y[:-9] + 1) % 3)
    assert (p.argmax(1) == y[:-9]).all()
    assert d[2] == 1.0
    np.testing.assert_allclose(p.sum(1), 1.0)
