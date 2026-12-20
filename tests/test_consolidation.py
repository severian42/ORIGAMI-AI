"""Known counterfactuals for the consolidation operator."""

import numpy as np
import pytest
from origami.consolidation import displacement, interaction, match_loss


def test_additive_nuisance_eliminated():
    rng = np.random.default_rng(38)
    a, b, c, d = rng.normal(size=(4, 12))
    z = np.array([a + i * b + j * c + i * j * d for i in [1, -1] for j in [1, -1]])
    expected = np.outer([1, -1, -1, 1], d)
    np.testing.assert_allclose(interaction(z), expected)
    np.testing.assert_allclose(interaction(interaction(z)), expected)
    np.testing.assert_allclose(interaction(z - expected), 0, atol=1e-12)
    q = rng.normal(size=z.shape)
    changed = q + displacement(q, z)
    np.testing.assert_allclose(interaction(changed), expected)
    np.testing.assert_allclose(changed - interaction(changed), q - interaction(q))


def test_amplitude_and_false_world():
    a = np.outer([1, -1, -1, 1], [0.5, 1, 0, 0])
    b = np.outer([1, -1, -1, 1], [0, 0, 3, 4])
    np.testing.assert_allclose(
        np.linalg.norm(a + displacement(a, b, "amplify"), axis=-1), 5
    )
    np.testing.assert_allclose(
        np.linalg.norm(displacement(a, b, "rotate")), np.linalg.norm(b - a)
    )
    x = np.vstack([a, b])
    np.testing.assert_allclose(x + displacement(x, x, "swap"), np.vstack([b, a]))
    np.testing.assert_allclose(displacement(a, b, "raw"), b - a)
    with pytest.raises(ValueError):
        displacement(a, b, "swap")
    with pytest.raises(ValueError):
        interaction(a[:-1])
    with pytest.raises(ValueError):
        interaction(a * np.nan)
    with pytest.raises(ValueError):
        displacement(a, x)


def test_single_prompt_learnability_and_ambiguity():
    # A linear receiver can recover the target if an individual view carries its sign.
    rng = np.random.default_rng(38)
    signs = np.array([1, -1, -1, 1])
    features = rng.normal(size=(23, 5))
    mapper = rng.normal(size=(5, 12))
    x = (features[:, None, :] * signs[None, :, None]).reshape(-1, 5)
    label = interaction(x @ mapper)
    fit = np.linalg.lstsq(x[:48], label[:48], rcond=None)[0]
    np.testing.assert_allclose(x[48:] @ fit, label[48:], atol=1.0e-10)
    # Identical features across the four views can only reconstruct their mean.
    flat = np.repeat(features, 4, axis=0)
    w = np.linalg.lstsq(flat, label, rcond=None)[0]
    np.testing.assert_allclose(flat @ w, 0, atol=1.0e-10)

    class Backend:
        float32 = np.float32
        stop_gradient = staticmethod(lambda v: v)
        square = staticmethod(np.square)
        mean = staticmethod(np.mean)

    assert match_loss(Backend, label.astype("f"), label.astype("f"), 1.0) == 0.0


def test_affine_consolidation_keeps_worlds_together_and_exports_matrix():
    from origami.linear_consolidation import fit_residual, fit_affine

    rng = np.random.default_rng(381)
    x = rng.normal(size=(160, 8))
    y = x @ rng.normal(size=(8, 6)) + rng.normal(size=6)
    groups = np.repeat(np.arange(16), 8)
    w, b, cost = fit_residual(x[:128], y[:128], groups)
    assert w.shape == (8, 6) and cost["chosen"] == 0.001 and min(cost["loss"]) < 0.0001
    np.testing.assert_allclose(x[128:] @ w + b, y[128:], atol=0.01)
    with pytest.raises(ValueError):
        fit_affine(x, y, 0)
    with pytest.raises(ValueError):
        fit_residual(x, y, np.zeros(160))


def test_wrong_world_targets_are_not_label_noise():
    from origami.consolidation import displacement

    y = np.tile([0, 1, 1, 0], 2)
    paired = y.reshape(2, 4)[::-1].ravel()
    assert np.array_equal(y, paired)
    h = np.eye(8)
    assert not np.allclose(displacement(h, h), displacement(h, h, "swap"))
