import numpy as np
import pytest
from origami.evidence_integration import (
    contrasts,
    mask_words,
    pick,
    integrate,
    margin_edit,
)


def test_geometry_recovers_original_measurements():
    z = np.random.default_rng(36).normal(size=(19, 5))
    e, a, b, c, d = contrasts(z).T
    p = e - a
    np.testing.assert_allclose(np.stack([e, p, p - b, p - c, d + p - b - c], axis=1), z)
    np.testing.assert_allclose(contrasts(z + 2)[:, 1:], contrasts(z)[:, 1:])


def test_distinct_words_and_abstain():
    ids = np.array([[3, 1, 2, 3, 2, -1], [3, 3, 1, 0, -1, 1]])
    ok = mask_words(ids, {"group": np.arange(4)}, np.array([[1], [1]]))
    assert ok.tolist() == [
        [True, False, True, False, False, False],
        [True, False, False, False, False, False],
    ]
    s = np.array([[0, 99, 4, 3, 9, 9], [4, 9, 9, 9, 9, 9]], float)
    j, m = pick(s, ok)
    assert j[0] == 2 and m[0] == 4 and np.isneginf(m[1])
    s[0, 1] = np.nan
    with pytest.raises(ValueError):
        pick(s, ok)


def test_no_second_retry_or_invalid_overwrite():
    base = np.array([[[4, 8]]])
    z = np.zeros(5, int)
    row = np.array([0, 0, 0, 1, 1])
    valid = np.array([1, 1, 0, 1, 1], bool)
    word = np.array([3, 7, 9, 4, 6])
    m = np.array([2.0, 2.0, 12.0, 1.0, 0.9])
    assert integrate(base, z, z, row, valid, word, m, 1).tolist() == [[[3, 8]]]
    m[1] += 0.01
    assert integrate(base, z, z, row, valid, word, m, 1).tolist() == [[[7, 8]]]
    assert base.tolist() == [[[4, 8]]]


def test_exact_linear_margin_and_trust_region():
    g = np.array([[3.0, 4.0], [3.0, 4.0], [0.0, 0.0]])
    x = np.tile([[0, 10.0]], (3, 1))
    v = margin_edit(g, [1.0, 100.0, 1.0], x)
    np.testing.assert_allclose((g * v).sum(1), [1.0, 4.0, 0.0])
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), [0.2, 0.8, 0.0])


def test_paid_contrast_recovers_joint_information():
    # XOR has no main effects. Centering suppresses a misleading row effect.
    interaction = np.array([[1.0, -1.0], [-1.0, 1.0]])
    p = interaction + np.array([[5.0], [-7.0]]) + np.array([[-10.0, 9.0]])
    v = np.stack(
        np.broadcast_arrays(p, p, p.mean(1)[:, None], p.mean(0)[None, :], p.mean()), -1
    )
    np.testing.assert_allclose(contrasts(v)[..., -1], interaction)
