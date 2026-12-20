import numpy as np
import pytest
from origami.relational_memory_v2 import Z, BANK, LOOKUP, PERM, W, RelationalMemoryV2


def test_decisions_and_cost():
    rng = np.random.default_rng(284)
    m = RelationalMemoryV2()
    for _ in range(2):
        m.begin(rng.dirichlet(np.ones(4), 4))
        for j in range(14):
            qs = rng.choice(BANK, 12, replace=False)
            for method in ["risk", "covariance"]:
                m.policy = method
                np.testing.assert_allclose(
                    m.values(qs), m._literal(qs), atol=1e-12, rtol=0
                )
            m.observe(qs[0], int(rng.choice([-1, 1])))
            assert 0 <= m.change <= 1
            np.testing.assert_allclose(m.topics.sum(1), 1)


def test_exact_and_recent():
    # Enumerate paths with two transitions. No transition approximation or XOR.
    rng = np.random.default_rng(108)
    x = rng.dirichlet(np.ones(4), 4)
    probs = np.prod(x[np.arange(4), Z], axis=1)
    h = 0.12
    T = np.full((24, 24), h / 23)
    np.fill_diagonal(T, 1 - h)
    m = RelationalMemoryV2(hazard=h, window=2).begin(x)
    q = [38, 223, 56]
    for i in q:
        m.observe(i, 1)
    a, b, c = 0.5 + 0.4 * LOOKUP[q]
    numer = np.einsum("iz,ij,jz,jk,kz,z->kz", a, T, b, T, c, probs, optimize=True)
    no = ((1 - h) ** 2) * a * b * c * probs
    np.testing.assert_allclose(numer / numer.sum(), m.p, atol=1e-14)
    np.testing.assert_allclose(1 - no.sum() / numer.sum(), m.change)
    old = m.context.copy()
    m.begin(x)
    np.testing.assert_allclose(old, m.context)
    np.testing.assert_allclose(x, m.topics)


def test_gauge_and_witness():
    # Same per-symbol likelihood. Giving every contrast cannot orient an unknown code book.
    rng = np.random.default_rng(270)
    m = RelationalMemoryV2(hazard=0).begin(np.full((4, 4), 0.25))
    for q in rng.choice(BANK, 60, replace=False):
        m.observe(q, int(W[q, 21]))
    np.testing.assert_allclose(m.topics, 0.25, atol=1e-12)
    assert np.mean((m.forecast(BANK) > 0.5) == (W[BANK, 21] > 0)) > 0.99
    assert np.linalg.matrix_rank(W[BANK]) == 189


def test_permuted_priors_and_batch():
    rng = np.random.default_rng(27)
    x = rng.dirichlet(np.ones(4), 4)
    a = RelationalMemoryV2().begin(x)
    b = RelationalMemoryV2().begin(x[:, PERM[7]])
    for q in rng.choice(BANK, 24):
        np.testing.assert_allclose(a.forecast(BANK), b.forecast(BANK), atol=1e-12)
        a.observe(q, -1)
        b.observe(q, -1)
        np.testing.assert_allclose(a.topics[:, PERM[7]], b.topics, atol=1e-12)
    with pytest.raises(ValueError):
        a.observe(-1, 1)
    with pytest.raises(ValueError):
        a.begin(np.ones((4, 4)))
    with pytest.raises(ValueError):
        a.forecast([299])
    with pytest.raises(RuntimeError):
        RelationalMemoryV2().forecast([1])
