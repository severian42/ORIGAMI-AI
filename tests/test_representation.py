"""CPU positive controls for the training-only geometric terms."""

import numpy as np
import pytest
from origami.representation import relational_loss


class Backend:
    def __getattr__(self, k):
        return getattr(np, k)

    def rsqrt(self, x):
        return 1 / np.sqrt(x)

    def stop_gradient(self, x):
        return x

    def logsumexp(self, x, axis):
        return np.logaddexp.reduce(x, axis=axis)


mx = Backend()


def twins():
    basis = np.eye(4, dtype=np.float32)
    signs = np.array([1, -1, -1, 1])[:, None]
    return np.vstack([basis[2] + basis[0] * signs, basis[3] + basis[1] * signs])


def test_pair_and_assignment_interaction():
    h = twins()
    assert relational_loss(mx, h, "orig") < 1.0e-6
    swapped = h.copy()
    swapped[[2, 3]] = swapped[[3, 2]]
    assert relational_loss(mx, swapped, "orig") > 0.3
    assert relational_loss(mx, h, "sham") > 0.25
    assert relational_loss(mx, np.zeros_like(h), "orig") == 1.0
    assert relational_loss(mx, h, "reconstruct") == 0.0


def test_shifts_rotations_and_wrong_groups():
    rng = np.random.default_rng(3718)
    x = rng.normal(size=(8, 16))
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    offsets = np.repeat(rng.normal(size=(2, 16)), 4, axis=0)
    np.testing.assert_allclose(
        relational_loss(mx, x, "orig"),
        relational_loss(mx, (x + offsets) @ q, "orig"),
        atol=1e-6,
    )
    assert np.isfinite(relational_loss(mx, x, "contrast"))
    with pytest.raises(ValueError):
        relational_loss(mx, x[:5], "orig")
    with pytest.raises(ValueError):
        relational_loss(mx, x, "unknown")


def test_sham_preserves_all_labels_and_depth():
    labels = np.array([1, 2, 2, 1, 1, 2, 2, 1])
    swap = [0, 1, 6, 7, 4, 5, 2, 3]
    np.testing.assert_array_equal(labels[swap], labels)
    np.testing.assert_allclose(
        relational_loss(mx, twins()[swap], "orig"), relational_loss(mx, twins(), "sham")
    )
