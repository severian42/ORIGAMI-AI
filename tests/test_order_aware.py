"""Regression tests for ORIGAMI order-dependent training weights."""

from dataclasses import asdict
import numpy as np
import pytest
from origami import OrderController


def test_guard_releases_and_blocks_spectral():
    c = OrderController(4)
    groups = np.array([-1, 0, 1, 2])
    np.testing.assert_array_equal(c.weights(groups), [0, 1, 1, 1])
    for _ in range(40):
        c.observe([0.5, 0.1, 0.3, 1.2], groups)
    assert c.weights(groups)[3] > 1.6
    assert c.spectral() == 0.025
    for _ in range(10):
        c.observe([0.5, 1.4, 0.3, 1.2], groups)
    assert c.spectral() == 0 and c.decision()[2] == 1 and c.decision()[0] > 1
    for _ in range(60):
        c.observe([0.5, 0.05, 0.3, 1.2], groups)
    assert c.spectral() == 0.025


def test_no_current_label_dependency_and_resume():
    c = OrderController(4)
    for i in range(16):
        c.observe([0.3, 0.5], [0, 2])
    prev = asdict(c)
    w = c.weights([[2, 0, -1], [-1, 1, 2]])
    assert prev == asdict(c)
    assert w.shape == (2, 3) and w[0, 2] == w[1, 0] == 0
    recovered = OrderController(**prev)
    c.observe([0.9], [2])
    recovered.observe([0.9], [2])
    assert c == recovered and c.low == prev["low"]


def test_validation():
    with pytest.raises(ValueError):
        OrderController(1)
    c = OrderController(4)
    with pytest.raises(ValueError):
        c.weights([3])
    with pytest.raises(ValueError):
        c.observe([np.nan], [1])
    with pytest.raises(ValueError):
        c.observe([1.0], [1, 2])


def test_invalid_groups_and_restored_state():
    c = OrderController(4)
    for values in ([True, False], [1.5, 0.5], [2.0, 0.0]):
        with pytest.raises(ValueError):
            c.weights(values)
    with pytest.raises(ValueError):
        OrderController(4, best=float("nan"))
    with pytest.raises(ValueError):
        OrderController(4, steps=-2)
