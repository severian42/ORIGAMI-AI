import numpy as np
import pytest
from origami.inverse_profile import gains, operator, predict, invisible


def test_transposition_and_obstruction():
    a = np.array([[4.0, 3.0, 6.0], [8.0, 7.0, 10.0]])
    assert np.array_equal(gains(a), gains(a + np.array([[5.0], [-1.0]])))
    assert invisible(gains(a), np.array([[0.0], [1.0]])) > 0.7
    with pytest.raises(ValueError):
        operator(a, a, -1.0)


def test_invert_low_rank_batched():
    rng = np.random.default_rng(444)
    x = rng.normal(size=(12, 2))
    y = x @ rng.normal(size=(2, 17)) + rng.normal(size=(1, 17))
    assert invisible(x, y) < 1.0e-10
    assert invisible(x[:, :1], y) > 1
    z = np.stack([x, x[:, ::-1]], axis=1)
    for penalty in (0.0, 0.001, 1.0):
        pred = predict(z[-1], *operator(z[:-1], y[:-1], penalty))
        assert np.allclose(pred[0], pred[1])
        assert np.allclose(pred[0], predict(x[-1], *operator(x[:-1], y[:-1], penalty)))
        if not penalty:
            assert np.allclose(pred, y[-1])


def test_single_batch():
    x = np.zeros((5, 3))
    y = np.arange(10).reshape(5, 2)
    for p in (0.0, 0.1):
        assert np.allclose(predict(np.zeros(3), *operator(x, y, p)), y.mean(0))
