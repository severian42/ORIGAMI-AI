from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from origami.evolve import RelationalPolicy, response_codes


def lessons():
    r, s, independent = np.asarray(list(product((1, -1), repeat=3))).T
    return dict(
        intents=np.eye(3)[[0, 1, 2, 0]],
        contexts=np.eye(2)[[0, 0, 0, 1]],
        signals=np.c_[r, r * s],
        answers=(np.array([r, -r, independent, r * s]) < 0).astype(int),
    )


def test_inverse_composition_held_out():
    b = lessons()
    g = RelationalPolicy.fit(**b)
    assert response_codes(b["signals"], b["answers"]).tolist() == [1, -1, 0, 2]
    s = b["signals"]
    repeated = lambda a, i: np.repeat(b[a][[i]], len(s), 0)
    rows = g.decide(repeated("intents", 1), repeated("contexts", 3), s, margin=0.01)
    assert all(x.effect == -2 for x in rows)
    assert np.array_equal([x.write for x in rows], -s[:, 1])
    for j in range(len(s)):
        one = g.decide(
            repeated("intents", 1)[:1], repeated("contexts", 3)[:1], s[[j]], margin=0.01
        )
        assert one[0].write == rows[j].write


def test_outcome_flip_swaps_sign_and_rotation_keeps_effect():
    b = lessons()
    ix = np.arange(7, -1, -1)
    b["answers"] = 1 - b["answers"][:, ix]
    b["signals"] = b["signals"][ix]
    q = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    b["intents"] = b["intents"] @ q
    gate = RelationalPolicy.fit(**b)
    decisions = gate.decide(b["intents"], b["contexts"], np.ones((4, 2)), margin=0.001)
    assert [x.effect for x in decisions] == [-1, 1, 0, -2]


def test_no_write_and_bounds():
    b = lessons()
    gate = RelationalPolicy.fit(**b)
    x = b["intents"]
    z = b["contexts"]
    s = np.ones((4, 2))
    s[3, 1] = 0.05
    rows = gate.decide(x, z, s, margin=0.03)
    assert [r.reason for r in rows] == ["active", "active", "suppress", "weak_signal"]
    assert all(d.write == 0 for d in gate.decide(x, z, s, margin=10))
    h = np.tile([3.0, 4.0], (4, 1))
    copy = h.copy()
    out = gate.apply(h, [1, 0], rows, dose=0.1)
    assert np.allclose(out - h, [[0.5, 0], [-0.5, 0], [0, 0], [0, 0]])
    assert np.array_equal(h, copy)
    assert np.array_equal(gate.apply(h, [1, 0], rows, dose=0), h)
    with pytest.raises(ValueError):
        gate.apply(h, [2, 0], rows, dose=0.1)
    with pytest.raises(ValueError):
        gate.apply(h, [1, 0], rows, dose=0.26)
    with pytest.raises(ValueError):
        gate.apply(h, [1, 0], [replace(d, write=2) for d in rows], dose=0.1)
    with pytest.raises(ValueError):
        gate.decide(x, z, s, margin=-0.1)
    with pytest.raises(ValueError):
        gate.decide(x, z[:2], s, margin=0.01)
    with pytest.raises(ValueError):
        gate.decide(x, z, s * 2, margin=0.01)


def test_contradiction_is_not_silently_dropped():
    b = lessons()
    b["intents"] = np.vstack([b["intents"], b["intents"][1]])
    b["contexts"] = np.vstack([b["contexts"], b["contexts"][3]])
    b["answers"] = np.vstack([b["answers"], b["answers"][3]])
    with pytest.raises(ValueError, match="counterexample"):
        RelationalPolicy.fit(**b)
    b["answers"][-1] = 1 - b["answers"][-1]
    RelationalPolicy.fit(**b)


@pytest.mark.parametrize(
    "defect",
    [
        "ambiguous",
        "partial",
        "conflict",
        "unbalanced",
        "zero",
        "missing",
        "nan",
        "float",
        "negative",
        "channel",
        "bad_shape",
    ],
)
def test_reject_bad_data(defect):
    b = lessons()
    if defect == "ambiguous":
        b["signals"][:, 1] = b["signals"][:, 0]
    if defect == "partial":
        b["answers"][2, 0] ^= 1
    if defect == "conflict":
        b["intents"][1] = b["intents"][0]
    if defect == "unbalanced":
        b["signals"][0, 0] *= -1
    if defect == "zero":
        b["answers"][0] = 0
    if defect == "missing":
        b["contexts"][1] = [1, 1]
    if defect == "nan":
        b["intents"][1, 1] = np.nan
    if defect == "float":
        b["answers"] = b["answers"].astype(float)
    if defect == "negative":
        b["answers"][2, 0] = -1
    if defect == "channel":
        b["answers"][1] = b["answers"][3]
    if defect == "bad_shape":
        b["answers"] = b["answers"][:, :-1]
    with pytest.raises(ValueError):
        RelationalPolicy.fit(**b)


def test_correspondence_sign_and_ambiguity():
    from origami.evolve import mapped_signals

    a = np.tile(np.eye(2), (3, 1, 1))
    b = a.copy()
    b[1] = b[1, ::-1]
    b[2] = 0
    z = mapped_signals([2.0, -0.5, 1], a, b)
    np.testing.assert_allclose(z, [[1, 1], [-0.5, 0.5], [1, 0]], atol=1e-12)
    with pytest.raises(ValueError):
        mapped_signals([1, 2], a, b)


def test_receiver_write_on_mlx():
    mx = pytest.importorskip("mlx.core")
    data = lessons()
    gate = RelationalPolicy.fit(**data)
    edits = gate.decide(
        data["intents"], data["contexts"], data["signals"][:4], margin=0.03
    )
    x = np.array([[0, 4], [3, 4], [1, 2], [2, 0]], dtype="f")
    direction = np.array([0.6, 0.8])
    actual = gate.apply_mlx(mx.array(x), direction, edits, dose=0.12)
    np.testing.assert_allclose(
        np.asarray(actual), gate.apply(x, direction, edits, dose=0.12), atol=1e-6
    )
    with pytest.raises(ValueError):
        gate.apply_mlx(mx.full(x.shape, mx.inf), direction, edits, dose=0.1)
