import numpy as np
import pytest
from itertools import combinations
from origami.inverse_capability import (
    complement_pairs,
    factorial_surface,
    dose_plan,
    feasible_menu,
    crossings,
)
from origami.inverse_completion import complete_quadratic

bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
keys = np.where(bits.sum(1) != 2)[0]


def test_menu():
    assert feasible_menu([[4, 0], [0, 2], [1, 0]], [0, 0.5, 1], [2, 1]) == 2
    assert feasible_menu([[3, 0]], [0], [1, 1]) is None
    assert feasible_menu([[1, 0], [1, 0]], [1, 1], [2, 1]) == 0
    with pytest.raises(ValueError):
        feasible_menu([[np.nan, 0]], [0], [1, 1])


def test_inverse_steps():
    grid = np.arange(1, 9) / 20
    for i, t in enumerate([0.25, 0.3125, 0.375, 0.5, 0.875]):
        idx, sign, n = dose_plan([0.01, -t], 0.08, 0.04, grid)
        assert n == [0, 4, 3, 2, 1][i]
        if n:
            assert (idx, sign) == (1, -1)
    with pytest.raises(ValueError):
        dose_plan([0.5], 0, 1, [1])


def test_ambiguity():
    a, b, c, d = bits.T
    avg = 1 - bits.sum(1) / 4
    v = (a - b) * (c - d) / 8
    assert np.all(v[keys] == 0)
    assert all((avg + v)[i] > 0.5 and (avg - v)[i] < 0.5 for i in [5, 10])
    assert np.array_equal((avg + v)[keys], (avg - v)[keys])
    with pytest.raises(ValueError):
        complete_quadratic(dict(zip(keys, avg[keys])), {3: 0, 12: 0})


def test_recover():
    rng = np.random.default_rng(61)
    basis = crossings(bits, [s for k in range(3) for s in combinations(range(4), k)])
    assert np.linalg.matrix_rank(basis[keys]) == 9
    exact = basis @ rng.normal(size=(11, 100))
    for a, b in combinations([3, 5, 6, 9, 10, 12], 2):
        if a + b == 15:
            continue
        result = complete_quadratic(
            dict(zip(keys, exact[keys])), {a: exact[a], b: exact[b]}
        )
        for k, z in result.items():
            assert np.allclose(z, exact[k])


def test_min_norm():
    y = np.random.default_rng(621).normal(size=(10, 32))
    z = factorial_surface(keys, y, 4)
    for k, v in complement_pairs(dict(zip(keys, y))).items():
        assert np.allclose(v, z[k])
