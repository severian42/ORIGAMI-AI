import numpy as np
import pytest
from origami import OrderLearner, order_contrasts, order_event, order_profile
from origami.evolve.disentangle import _pack, _split, _patches, MODES
from origami.evolve.binding import _schedule, _inputs


def sample(key="note", item="poem"):
    return order_event(
        key,
        ("X", "Y"),
        ("Writer of the " + item + ": {name}", "Editor: {name}"),
        ("Who wrote it?", "Who edited?"),
        ordinal=("Who was listed first?", "Who was listed last?"),
    )


def answers(e, k):
    return [r["answer"] for r in e[k]]


def test_order_and_role_tables():
    x = sample()
    r, o = (answers(x, k) for k in ("role", "order"))
    assert r == list("XYYXXYYX") and o == list("XYYXYXXY")
    for k in ("role", "order"):
        for a, b in zip(x[k][:4], x[k][4:]):
            xa, xb = (v["prompt"].splitlines() for v in (a, b))
            assert xa == xb[1::-1] + xb[2:]
    v = order_profile([x], r, o)
    assert (v["role"], v["order"], v["flips"], v["order_both"], v["joint"]) == (
        8,
        8,
        0,
        4,
        1,
    )
    packed = _pack([x])
    assert _split(
        [x], [row["answer"] for group in packed for row in group["rows"]]
    ) == (r, o)
    assert order_profile([x], r, r)["order_both"] == 0


def test_shortcut_controls():
    x = sample()
    o = answers(x, "order")
    first = order_profile([x], list("XXYYYYXX"), o)
    assert (first["flips"], first["role"], first["strict_position"]) == (4, 4, 1)
    stuck = order_profile([x], list("XXXXXXXX"), o)
    assert (
        stuck["flips"] == 0 and stuck["strict_identity"] == 1 and not stuck["complete"]
    )
    missing = order_profile([x], [None] * 8, o)
    assert missing["invalid"] == 8 and missing["role_both"] == 0
    with pytest.raises(ValueError):
        order_profile([x], o[:7], o)


def test_factorial_integrity():
    for field in ("role", "order"):
        x = sample()
        x[field][5]["prompt"] = "Changed " + x[field][5]["prompt"]
        with pytest.raises(ValueError):
            _pack([x])
        x = sample()
        x[field][3]["answer"] = "U"
        with pytest.raises(ValueError):
            _pack([x])
    with pytest.raises(ValueError):
        _pack([sample(), sample()])
    for bad in (("x", "{name}"), ("{name!r}", "{name}"), ("{name} {name}", "{name}")):
        with pytest.raises(ValueError):
            order_event("test", ["A", "B"], bad, ["Left?", "Right?"])
    g = _pack([sample()])
    with pytest.raises(ValueError):
        _inputs(g, g, [])
    with pytest.raises(ValueError):
        OrderLearner.config("x")


def test_matched_budget():
    events = _pack([sample(str(i), str(i)) for i in range(4)])
    batches = [_schedule(OrderLearner.config(k, steps=12), events, 6) for k in MODES]
    assert all(b == batches[0] for b in batches)
    for b in batches[0]:
        assert len(set(b)) == 10 and b[:8] == list(range(b[0], b[0] + 8))
        assert b[0] % 8 == 0 and min(b[8:]) >= 32 and max(b[8:]) < 38


def test_residual_math_and_controls():
    l, a, q = 1 - 2 * np.indices((2, 2, 2)).reshape(3, 8)
    eye = np.eye(6)
    x = np.stack([l * a, a * q, l * a * q], 1) @ eye[:3] + eye[3] + l[:, None] * eye[4]
    np.testing.assert_allclose(order_contrasts(x), eye[:3])
    d, patches = _patches(x.astype(np.float32))
    for key, expected in (
        ("erase", [0, 1, 1]),
        ("reverse", [-1, 1, -1]),
        ("role", [1, -1, 1]),
        ("ordinal", [1, 1, -1]),
    ):
        np.testing.assert_allclose(
            order_contrasts(x + patches[key]), eye[:3] * np.array(expected)[:, None]
        )
    for k, c in (("erase", "position_control"), ("reverse", "rotate")):
        np.testing.assert_allclose(
            np.linalg.norm(patches[k], axis=-1), np.linalg.norm(patches[c], axis=-1)
        )
        np.testing.assert_allclose((patches[k] * patches[c]).sum(-1), 0)
    for bad in (np.ones(8), np.ones((4, 8)), np.full((8, 8), np.nan)):
        with pytest.raises(ValueError):
            order_contrasts(bad)


def test_restore_after_exception():
    class Dummy(OrderLearner):
        def reset(self):
            self.active = False
            return self

        def load_candidate(self, folder):
            self.active = True
            raise ValueError("failed check")

    d = object.__new__(Dummy)
    with pytest.raises(ValueError, match="failed check"):
        d.screen("absent", [], guards=[])
    assert not d.active


def test_common_vocabulary_projection():
    from origami import remove_position_bias

    l, a, q = 1 - 2 * np.indices((2, 2, 2)).reshape(3, 8)
    # Only one component is suppressed, including on the order task.
    mixture = 2 * l * a + 3 * l * a * q + 4 * a * q + 5
    target = mixture - 2 * l * a
    np.testing.assert_allclose(remove_position_bias(mixture), target)
    rng = np.random.default_rng(24)
    raw = rng.normal(size=(4, 8, 32))
    clean = remove_position_bias(raw)
    np.testing.assert_allclose(order_contrasts(clean)[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(
        order_contrasts(clean)[:, 1:], order_contrasts(raw)[:, 1:], atol=1e-12
    )
    np.testing.assert_allclose(remove_position_bias(clean), clean, atol=1e-12)
    np.testing.assert_allclose(remove_position_bias(raw[:, :, ::-1]), clean[:, :, ::-1])
    with pytest.raises(ValueError):
        remove_position_bias([1, 2, 3, 4])
    with pytest.raises(ValueError):
        remove_position_bias(np.full(8, np.inf))
