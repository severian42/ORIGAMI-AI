import numpy as np
import pytest
from origami import adaptive_representation as arc


def panel():
    sign = np.tile([1, -1, -1, 1], 4)
    y = (1 + sign) // 2
    h = np.stack([sign, sign * 0 + 2], axis=1)
    p = np.zeros((4, 16, 3))
    p[:, :, 0] = y
    p[1, :, 0] = 0
    p[1, :, 1] = -2
    p[2, :, 1] = -0.1
    p[3, :, 1] = -0.4
    return h, p, y, [True, False]


def test_known_relation_receiver():
    z = arc.measure(*panel())["target"]
    assert z["quality"] == z["share"] == z["stability"] == 1
    assert z["used"] == [1.0, 0.5, 2.0]
    assert np.isclose(z["specific"][-1], 0.3)
    h, p, y, d = panel()
    p[1] = p[0]
    assert arc.measure(h, p, y, d)["target"]["used"] == [0.0, 0.0, 0.0]


def test_nuisance_rotation():
    h, p, y, d = panel()
    u = arc.measure(h, p, y, d)
    v = arc.measure(h[:, ::-1] + 40, p, y, d)
    for mode in arc.MODES:
        assert np.allclose(arc.features("oc", u, mode), arc.features("oc", v, mode))


def test_refuse_unpaired_or_nonfinite():
    h, p, y, d = panel()
    with pytest.raises(ValueError):
        arc.measure(h, p, y[::-1] * 0, d)
    p[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        arc.measure(h, p, y, d)
    with pytest.raises(ValueError):
        arc.choose([[1, 1], [1, np.nan]])


def test_protection_and_ties():
    assert arc.choose([[0.01, 0], [0.04, -0.03]]) == "c"
    assert arc.choose([[0, 0], [0.09, -0.08]]) == "stop"
    assert arc.choose([[0.03, 0], [0.03, 0]]) == "c"
    assert arc.choose([[0.03, 0], [0.06, -0.01]]) == "o"


def test_block_contrast():
    x = np.array([[-1, 1], [1, 1]] * 4)
    y = np.array([[[0.0, 0], [0.1 * v, 0.0]] for v in x[:, 0]])
    m = arc.fit(x, y, 1)
    assert [arc.choose(p) for p in arc.forecast(m, x[:2])] == ["stop", "o"]
    assert np.array_equal(arc.forecast(m, x[:1])[0], arc.forecast(m, x[0])[0])
