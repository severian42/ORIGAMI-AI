"""Decision freedom, protection, native receiver and evidence controls."""

import numpy as np
import pytest
from origami import InvariantConsolidator
from origami.evolve.consolidate68 import solve, inverse, protect, assess, numeric_view


def test_crossing_and_linear_inverse():
    zero = np.array([1.0, -2.0, 0.0, 9.0])
    delta = np.array([2.0, 2.0, -1.0, 1.0])
    b, ok = inverse(zero - delta, zero, zero + delta)
    assert np.allclose(b, [-0.2, 0.4, 0, -0.4]) and ok.tolist() == [
        True,
        True,
        False,
        True,
    ]
    a = np.eye(4)
    prior = np.array([0.6, -0.7, 0, 0])
    y = np.array([1.0, -1.0, 1.0, -1.0])
    fit = solve(a, np.zeros(4), y, 2, prior, "elastic", 0.1)
    assert np.allclose(fit[:2], prior[:2]) and np.allclose(fit[2:], 0.58 * y[2:] / 1.1)


def test_protection_operates_only_on_the_observed_subspace():
    x = np.eye(5)[:4]
    old = np.zeros(5)
    new = np.array([3.0, 4.0, 1.0, 3.0, 5.0])
    z = np.array([1.0, -1.0, -2.0, -2.0])
    s = np.array([1.0, 2.0, 1.0, 0.0])
    assert np.allclose(
        protect(old, new, x, z, s, "cone"), [3.0, 0.275, 1.0, 0.0, 5.0], atol=1e-6
    )
    assert np.allclose(
        protect(old, new, x, z, s, "pin"), [0.0, 0.0, 1.0, 0.0, 5.0], atol=1e-6
    )
    assert np.array_equal(protect(old, new, x, z, s, "none"), new)


def test_individual_and_pair_veto_are_distinct():
    old = np.array([1.0, 1.0, -1.0, 1.0])
    new = np.array([-1.0, -1.0, 1.0, -1.0])
    assert not assess(old, new, 2, "strict")["eligible"]
    assert assess(old, new, 2, "pairs")["eligible"]
    assert not assess(np.array([1.0, -1.0, -1.0, 1.0]), new, 2, "pairs")["eligible"]
    assert not assess(old, old, 2, "pairs")["eligible"]


def test_numeric_is_explicit_and_has_no_order_lookup():
    x = numeric_view(["oak x 3", "X oak 5", "oak x", "x 4 5"], [4.0, 1.0])
    assert not x[2:].any()
    assert np.all(x[0, :2048] == x[1, :2048]) and np.allclose(x[0, 2048:], -x[1, 2048:])
    for kw in [
        dict(numeric=(0, 0)),
        dict(guard="invalid"),
        dict(anchor="oops"),
        dict(ridge=0.0),
        dict(cap=0.9),
    ]:
        with pytest.raises(ValueError):
            InvariantConsolidator("unopened", **kw)


def test_transformers_edit_restore(tmp_path):
    from test_generative import tiny

    path = tiny(tmp_path)
    kw = dict(backend="hf", labels=("red", "blue"), device="cpu")

    def pairs(start, size):
        return [(f"red {i}", f"blue {i}") for i in range(start, start + size)]

    def check(q, y):
        return q.startswith(y)

    test = [pairs(10, 2), pairs(30, 2)]
    qs = [q for g in test for p in g for q in p]
    dest = tmp_path / "r.safetensors"
    with InvariantConsolidator(path, guard="off", **kw) as m:
        base = m.predict(qs, trace=True)
        assert np.allclose(
            base["margins"], m._r._logits(m._r._view(qs).last), atol=1e-6
        )
        with pytest.raises(ValueError):
            m.teach(pairs(0, 8), checks=pairs(8, 2), verify=lambda *a: True)
        for j in (0, 20):
            m.teach(pairs(j, 8), checks=pairs(j + 8, 2), verify=check)
        final = m.predict(qs, trace=True)
        a = m.audit(test, verify=check)
        assert (
            a["margins"][-1] == final["margins"] and a["margins"][0] == base["margins"]
        )
        assert max(final["relative_edit"]) <= 0.16 and final != base
        assert a["reverse"] != final["margins"]
        assert not m._r._net.net.model.layers[-1]._forward_pre_hooks
        with pytest.raises(ValueError):
            m.audit([pairs(0, 2), test[1]], verify=check)
        with pytest.raises(ValueError):
            m.teach(pairs(0, 8), checks=pairs(8, 2), verify=check)
        assert m.version == 2
        key = m.save_receiver(dest)
        with pytest.raises(FileExistsError):
            m.save_receiver(dest)
        assert (
            m.rollback() == 1
            and m.predict(qs, trace=True)["margins"] == a["margins"][1]
        )
        assert m.rollback() == 0 and m.predict(qs, trace=True) == base
        with pytest.raises(ValueError):
            m.rollback()
    with pytest.raises(RuntimeError):
        m.predict(qs)
    with InvariantConsolidator(path, **kw) as m:
        assert m.load_receiver(dest) == key
        assert (
            m.predict(qs, trace=True) == final
            and m.predict(qs, version=0, trace=True) == base
        )
        with pytest.raises(RuntimeError):
            m.teach(pairs(0, 8), checks=pairs(8, 2), verify=check)
    with InvariantConsolidator(path, numeric=(8, 4), **kw) as m:
        with pytest.raises(ValueError):
            m.load_receiver(dest)
