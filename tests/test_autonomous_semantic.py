import numpy as np
import pytest
from origami.inquiry.autonomous_graph import (
    atlas,
    graph,
    contrast,
    select,
    I,
    J,
    P,
    E,
    closure,
    partitions,
)
from origami.inquiry.autonomous_memory import encode, options

SPEC = dict(rho=0, tri=2, offset=0, temp=1.5)


def test_unlabeled_partitions_and_symmetries():
    H, A, K = atlas()
    assert H.shape == (4140, 28)
    assert len(set(partitions())) == 4140
    assert np.array_equal(np.bincount(K)[1:], [1, 127, 966, 1701, 1050, 266, 28, 1])
    assert np.all(A.reshape(-1, 3, 8)[:, 2, -1] == 1)
    assert np.allclose(P @ P, P)
    assert np.allclose(P @ np.ones(28), 0)
    x = np.random.default_rng(49).normal(size=(8, 8))
    x += x.T
    idx = np.array([4, 0, 1, 3, 5, 2, 6, 7])
    a, n, _ = graph(x[I, J][None], SPEC)
    b, m, _ = graph(x[idx[I], idx[J]][None], SPEC)
    assert np.allclose(a[:, :, idx], b)
    assert np.allclose(n, m)


def test_unknown_count_perfect_measurements_and_ties():
    for y in [
        [0] * 6 + [1] * 2,
        [0] * 5 + [1] * 3,
        [0] * 5 + [1] * 2 + [2],
        [0] * 4 + [1] * 3 + [2],
        [0] * 4 + [1] * 4,
    ]:
        a = np.array(y)
        eq = a[:, None] == a
        x = (2.0 * eq[I, J] - 1.0)[None]
        A, K, H = graph(x * 60, SPEC)
        assert K.argmax() == len(set(y))
        assert np.allclose(H, eq[I, J])
        assert np.allclose(A[0, 2], eq[-1])
        if len(set(y)) == 2:
            assert np.allclose(closure(60 * x), x)
        if y.count(0) == y.count(1):
            assert np.allclose(A[0, :2], 0.5)
        else:
            assert np.allclose(A[0, 0], eq[0]) and np.allclose(A[0, 1], eq[-1])
    A, _, _ = graph(np.zeros((1, 28)), SPEC)
    assert np.allclose(contrast(A[:, :2]), 0)


def test_receiver_reversibility_and_bounds():
    h = np.random.default_rng(12).uniform(size=(2, 3, 8))
    old = h.copy()
    r = np.eye(3)[:2]
    assert np.allclose(select(h, r, "soft"), select(h, r, "hard"))
    assert np.max(abs(contrast(select(h, r)))) <= 1
    assert np.array_equal(h, old)
    with pytest.raises(ValueError):
        select(h, r, "oracle")
    with pytest.raises(ValueError):
        encode(None, ["short"])
    with pytest.raises(ValueError):
        options(None, ["wrong", "size"])
