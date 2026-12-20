import numpy as np
import pytest
from origami.relational_memory import (
    BASIS,
    BANK,
    RelationalMemory,
    SymbolIndex,
    moments,
    _contract,
    INDEX,
)


def test_interaction_no_main_effect():
    x = np.indices((4,) * 6).reshape(6, -1).T
    k = INDEX[(1, 2, 0, 0, 3, 0)]
    y = BASIS[1, x[:, 0]] * BASIS[2, x[:, 1]] * BASIS[3, x[:, 4]]
    np.testing.assert_equal(moments(np.eye(4)[x], [k]).ravel(), y)
    for i in range(6):
        for j in range(i):
            assert np.all(np.bincount(x[:, i] * 4 + x[:, j], weights=y) == 0)


def test_edit_and_match_full_enumeration():
    rng = np.random.default_rng(362)
    a = rng.integers(4, size=(192, 6))
    b = rng.integers(4, size=(72, 6))
    y = BASIS[1, a[:, 0]] * BASIS[2, a[:, 1]] * BASIS[3, a[:, 2]]
    v = -BASIS[1, b[:, 0]] * BASIS[2, b[:, 1]] * BASIS[1, b[:, 4]]
    for literal in [False, True]:
        m = (
            RelationalMemory(literal=literal)
            .fit(np.eye(4)[a], y)
            .adapt(np.eye(4)[b], v)
        )
        np.testing.assert_array_equal(m.rule, [1, 2, 0, 0, 1, 0, -1])
        np.testing.assert_array_equal(m.predict(np.eye(4)[b]), v)
        wrong = np.roll(v, 1)
        m.adapt(np.eye(4)[b], wrong)
        assert np.mean(m.predict(np.eye(4)[b]) == v) < 0.9
    with pytest.raises(ValueError):
        RelationalMemory().adapt(np.eye(4)[b], v)


def test_contraction_basis_relabeling():
    rng = np.random.default_rng(88)
    a = rng.dirichlet(np.ones(4), (25, 6))
    w = rng.normal(size=len(BANK))
    np.testing.assert_allclose(
        _contract(a, np.arange(len(w)), w),
        moments(a, np.arange(len(w))) @ w,
        atol=1e-10,
    )
    y = rng.choice([-1, 1], 25)

    def f(q):
        return RelationalMemory(literal=True).fit(q, y).adapt(q, -y).predict_proba(q)

    np.testing.assert_allclose(f(a), f(a[:, :, [2, 0, 3, 1]]), atol=1.0e-10)


def test_key_translation():
    rng = np.random.default_rng(25)
    k = rng.normal(size=(17, 2, 10))
    v = rng.normal(size=(2, 10))
    model = SymbolIndex(k, np.arange(4), np.arange(4))
    ref = model.read(k)
    model.align(k, k + v)
    np.testing.assert_allclose(model.read(k + v), ref, atol=1e-11)
