"""Verify discrete solver and intervention invariants without MLX."""

from itertools import product
import math
import numpy as np
import pytest
from origami import RankBudget, placement_scores
from origami.placement import contrast, pool_scores


def utility(s, plan):
    return sum(v * math.log1p(r / 4) for r, v in zip(plan, s))


def test_exhaustive():
    rng = np.random.default_rng(70)
    for n, k in [(5, 3), (4, 2), (3, 3)]:
        for total in range(2 * k, 6 * k + 1, 2):
            bud = RankBudget(n, total, k, 2, 6, 2)
            valid = [
                p
                for p in product((0, 2, 4, 6), repeat=n)
                if sum(p) == total and np.count_nonzero(p) == k
            ]
            for scores in [np.zeros(n), np.ones(n), *rng.random((5, n))]:
                plan = bud.allocate(scores)
                assert plan in valid
                assert utility(scores, plan) == pytest.approx(
                    max(utility(scores, r) for r in valid)
                )


def test_walsh_pair():
    M = np.stack([contrast(a) for a in ["binding", "query", "edit"]])
    assert np.allclose(M @ M.T, np.eye(3) / 4)
    assert np.array_equal(M @ np.ones(4), [0, 0, 0])
    # Arbitrary additive effects of context and question must vanish.
    rng = np.random.default_rng(3212)
    for _ in range(20):
        a, b, c, d = rng.normal(size=4)
        z = np.array([a + c, a + d, b + c, b + d])
        assert abs(M[0] @ z) < 1e-12
        assert M[0] @ (z + 4 * M[0]) == pytest.approx(1.0)


def test_score_invariant_to_units_and_edit_axis():
    e = np.random.default_rng(731).lognormal(size=(3, 4, 11))
    scores = placement_scores(e)
    assert np.allclose(scores, placement_scores(e[[0, 2, 1]]))
    assert np.allclose(scores, placement_scores(e * np.arange(1, 13).reshape(3, 4, 1)))
    assert np.allclose(placement_scores(e, 1), placement_scores(e[[1, 0, 2]]))
    assert RankBudget().parameters(RankBudget().allocate(scores)) == 585728
    assert sorted(RankBudget().allocate(scores, flat=True)) == [0] * 7 + [22] * 4
    assert sorted(RankBudget(sites=11, minimum=4).allocate(np.ones(11))) == [8] * 11


def test_invalid_budget_and_energies():
    with pytest.raises(ValueError):
        RankBudget(total=90, sites=2)
    with pytest.raises(ValueError):
        RankBudget(total=87)
    with pytest.raises(ValueError):
        RankBudget(slots=2)
    with pytest.raises(ValueError):
        RankBudget().allocate([-1] * 11)
    with pytest.raises(ValueError):
        RankBudget().parameters([8] * 10)
    for a in (np.zeros((4, 11)), np.full((4, 11), np.nan), np.ones(11)):
        with pytest.raises(ValueError):
            pool_scores(a)


def test_pilot_rectangles():
    from origami.mlx_placement import validate_squares

    x = np.array([[[1, 2, 3], [1, 2, 4], [7, 2, 3], [7, 2, 4]]])
    y = np.array([[10, 11, 11, 10]])
    assert validate_squares(x, y)[0].dtype == np.int32
    for bad in [x[:, :2], x * 0, x - 10, np.array([[[1], [2], [3], [4]]])]:
        with pytest.raises(ValueError):
            validate_squares(bad, y)
    for bad in [y * 0, y + 128000, y.astype(float), y[:, :1]]:
        with pytest.raises(ValueError):
            validate_squares(x, bad)
