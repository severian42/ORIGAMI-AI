import numpy as np
import pytest
from origami.inquiry.semantic_partition import (
    I,
    J,
    INCIDENCE,
    SAME,
    SETS,
    PROJECT,
    infer,
    signal,
    views,
)
from origami.inquiry.semantic_memory import encode, question


def test_inverse_and_missing_information():
    for r in (0, 0.5, 1):
        assert np.allclose(infer((2 * SAME - 1) * 12, rho=r), SETS, atol=0.0001)
        uniform = infer(np.zeros(10), rho=r)
        assert np.allclose(uniform, 0.6)
        assert np.allclose(signal(uniform), 0)
    assert np.array_equal(signal(SETS), SETS * 2 - 1)


def test_fixed_size_nuisance_projection():
    x = np.random.default_rng(48).normal(size=(12, 10))
    off = np.arange(5) @ INCIDENCE.T
    assert np.allclose(PROJECT @ PROJECT, PROJECT)
    assert np.allclose(infer(x + off, rho=1.0), infer(x, rho=1.0))
    assert not np.allclose(infer(x + off, rho=0.5), infer(x, rho=0.5))
    assert np.allclose(infer(x).sum(-1), 3.0)
    for key in ("map", "degree"):
        assert np.allclose(infer(x, key).sum(-1), 3.0)


def test_relabelling_and_shift():
    r = np.random.default_rng(125)
    h = r.normal(size=(4, 6, 2, 2, 5, 8))
    shift = r.normal(size=h.shape[1:])
    c = h.mean(0)
    assert np.allclose(
        views(h, c)["center"], views(h + shift, c + shift)["center"], atol=1e-6
    )
    w = r.normal(size=(5, 5))
    w += w.T
    perm = r.permutation(5)
    assert np.allclose(
        infer(w[I, J], rho=0.5)[perm], infer(w[perm[I], perm[J]], rho=0.5)
    )


def test_boundaries():
    with pytest.raises(ValueError):
        encode(None, [["test"] * 5])
    with pytest.raises(ValueError):
        question(None, 3, 1, 0, ["a", "b"])
    with pytest.raises(ValueError):
        infer(np.zeros(7))


def test_endpoint_penalty_is_a_degree_correction():
    # In K5 with a 3:2 split, each vertex has 1 + membership within-group links.
    # E.T E = 3I + 11.T, so only 1/3 of the nonconstant component survives inversion.
    e = np.random.default_rng(1008).normal(size=(100, 10))
    assert np.array_equal(SAME @ INCIDENCE, 1 + SETS)
    for rho in (0.0, 0.5, 1.0):
        d = e @ INCIDENCE
        scores = e @ SAME.T - rho / 3 * d @ SETS.T
        corrected = (e - rho * (e @ PROJECT)) @ SAME.T
        assert np.allclose(np.diff(scores, axis=1), np.diff(corrected, axis=1))
