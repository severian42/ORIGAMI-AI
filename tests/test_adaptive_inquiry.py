import numpy as np
from origami.adaptive_inquiry import allocate, null_posterior, release, reply_features


def test_duplicate_or_missing_links():
    docs = np.arange(24).reshape(1, 4, 6)
    docs[:, 1] = docs[:, 0]
    p, null, counts = null_posterior(np.zeros((1, 4, 4)), docs)
    np.testing.assert_allclose(p, 0.25)
    np.testing.assert_allclose(null, 0.25)
    np.testing.assert_array_equal(counts, [[2, 2, 1, 1]])
    np.testing.assert_allclose(p[:, :, 0], p[:, :, 1])


def test_no_reply_isolation():
    rng = np.random.default_rng(6)
    arrays = [
        rng.normal(size=(4, *k))
        for k in (
            (4, 4, 10),
            (4,),
            (4, 4),
            (4, 4),
            (4, 4),
            (4, 4, 4),
            (4,),
            (4, 4),
            (4, 32),
        )
    ]
    arrays[6][:] = -1
    y = reply_features(*arrays, "orig")
    for k in (4, 5, 7, 8):
        arrays[k][:] = 3
    np.testing.assert_array_equal(y, reply_features(*arrays, "orig"))


def test_adaptive_budget_and_release():
    g = np.eye(4)[None] * np.arange(4)
    harm = np.ones_like(g) * 0.5
    q = allocate(g, harm)
    np.testing.assert_array_equal(q, [[-1, -1, 2, 3]])
    z = release(
        np.zeros((1, 4)),
        q,
        np.ones((1, 4)),
        np.array([[1, 1, 0.5, 1]]),
        np.full((1, 4), 0.7),
    )
    np.testing.assert_array_equal(z, [[0, 0, 0, 1]])
    assert (allocate(g, g * 2, force=False) == -1).all()
