from origami.inverse_decision import plausible, commit
import numpy as np
import pytest


def test_scale_and_infeasible():
    assert plausible([0, -10]).tolist() == [True, False]
    assert plausible([-1e4, -1e4 - 10]).tolist() == [True, False]
    a = [[True, False], [False, True]]
    assert commit(plausible([0, -10]), a, [0, 1]) == 0
    assert commit(plausible([0, 0]), a, [0, 1]) is None
    with pytest.raises(ValueError):
        plausible([0, float("nan")])
    with pytest.raises(ValueError):
        commit([False, False], a, [0, 1])


def test_common_choice():
    live = plausible([0.0, 0.0, -100.0])
    ok = np.array([[1, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0]], bool)
    assert commit(live, ok, [1, 1, 3, 2]) == 3
    assert commit(live, ok, [1, 1, 2, 2]) == 2
