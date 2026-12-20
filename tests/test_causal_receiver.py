import numpy as np
import pytest
from origami.causal_receiver import (
    component,
    displacement,
    validate,
    centroid_reference,
    update_inputs,
)


def fixture():
    y = np.array([1, 0, 0, 1] * 2)
    signs = 2 * y - 1
    x = np.random.default_rng(60).normal(size=(8, 4, 32)).astype("f")
    x[:, -1, 0] = signs
    return x, y


def test_known_answer_and_nuisance():
    h, y = fixture()
    x = h[:, -1]
    u = component(np, x)
    patch = x + displacement(np, x, "orig")
    assert np.array_equal(patch[:, 0] > 0, 1 - y)
    assert np.array_equal((x - u)[:, 0], np.zeros(8))
    for vector in ([1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1]):
        assert np.allclose(np.tile(vector, 2) @ (patch - x), 0, atol=1e-6)
    assert np.allclose(patch + displacement(np, patch, "orig"), x, atol=1e-6)
    assert np.allclose(patch, centroid_reference(x, y), atol=1e-6)
    assert np.allclose(
        np.linalg.norm(patch - x, axis=1),
        np.linalg.norm(displacement(np, x, "rotated"), axis=1),
    )


def test_label_transport_equivalence_survives_permutation():
    h, y = fixture()
    x = h[:, -1]
    p = np.array([0, 2, 3, 1, 7, 5, 6, 4])
    assert np.allclose(
        centroid_reference(x[p], y[p]), (x + displacement(np, x, "orig"))[p], atol=1e-6
    )


def test_known_missing_reader():
    # Positive control. Two independent features. Read only the first initially,
    # then fit the correct second feature on completely fixed inputs.
    h, y = fixture()
    a = 2 * y - 1
    b = np.tile([1, 1, -1, -1], 2)
    x = np.stack([b, a], 1).astype("f")
    original = x.copy()
    assert np.mean((x[:, 0] > 0) == y) == 0.5
    delta = displacement(np, x, "orig")
    w = np.linalg.lstsq(np.vstack([x, x + delta]), np.r_[a, -a], rcond=None)[0]
    assert np.all((x @ w > 0) == y) and np.all(((x + delta) @ w > 0) != y)
    assert np.array_equal(x, original)


def test_mask_and_targets():
    h, y = fixture()
    validate(y)
    for portion in (2, 4):
        for i in range(4):
            x, z = update_inputs(np, h, y, "orig", portion, i)
            assert (y != z).sum() == portion
            assert np.array_equal(z, x[:, -1, 0] > 0)
            assert np.array_equal(h[:, :-1], x[:, :-1])
    with pytest.raises(ValueError):
        validate(y[[0, 3, 2, 1, 4, 5, 6, 7]])
