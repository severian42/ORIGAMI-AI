"""Local receiver invariants and counterfactual design."""

import numpy as np
import pytest
from origami.portable.receiver import solve_receiver, design, restrict
from origami.portable.memory import add, search
from types import SimpleNamespace

H = np.array(
    [
        [1.0, 1.0, 0.0, 20.0],
        [1.0, 0.0, 0.0, 20.0],
        [0.0, 0.0, 1.0, 20.0],
        [0.0, 0.0, 0.0, 20.0],
    ]
)


def test_minimum_norm_and_order_protection():
    z, d = solve_receiver(H)
    delta = z - H[0]
    a, b, c, e = H
    signal = (a + b - c - e) / 2
    constraints = np.stack([signal, a - b, c - e])
    expected = np.linalg.lstsq(constraints, [signal @ signal, 0, 0], rcond=None)[0]
    np.testing.assert_allclose(delta, expected, atol=1e-6)
    assert d["leakage"] < 1e-8 and d["response"] == pytest.approx(1)
    z2, _ = solve_receiver(H[[1, 0, 3, 2]])
    np.testing.assert_allclose(z2 - b, delta)
    reverse, _ = solve_receiver(H, "reverse")
    np.testing.assert_allclose(reverse - a, -delta)
    clipped, metrics = solve_receiver(H, limit=0.01)
    assert np.linalg.norm(clipped - a) / np.linalg.norm(a) == pytest.approx(
        0.01, abs=1e-6
    )
    assert metrics["response"] < 1
    assert solve_receiver(H, "contrast")[1]["leakage"] > 0


def test_preserve_on_ambiguity():
    h = H.copy()
    h[:, :1] = 0
    for data in (h, H[[0, 1, 0, 1]]):
        out, stats = solve_receiver(data)
        assert stats["relative"] == 0
        np.testing.assert_array_equal(out, data[0])
    h = H.copy()
    h[:, 1:3] *= 10
    assert solve_receiver(h)[1]["reason"] == "disagreement"
    for value in [float("nan"), -1, 0.51]:
        with pytest.raises(ValueError):
            solve_receiver(H, limit=value)
    for value in (H[:3], H * np.nan, H * 0):
        with pytest.raises(ValueError):
            solve_receiver(value)
    with pytest.raises(ValueError):
        solve_receiver(H, "invalid")


NOTES = [
    "The Luna vessel is piloted by Marco.",
    "The Nova vessel is piloted by Ellen.",
    "Ellen lives in Zurich.",
    "Marco lives in Lima.",
]
Q = "Where does the pilot of the Luna vessel live?"


def records(notes):
    x = np.ones((3, 2, 8))
    rows = []
    for i, n in enumerate(notes):
        rows.append(add(rows, n, x, i))
    return rows


def test_real_join_and_no_cross_memory_write():
    rows = records(NOTES)
    selected, links, bad = search(rows, Q, np.ones((3, 2, 8)), 2, False)
    f = design(rows, selected, Q)
    assert links and not bad and f.evidence == (0, 3) and f.peer == 2
    assert "Marco lives in Zurich." in f.views[2] and "Zurich" not in f.views[0]
    assert [r.text for r in rows] == NOTES
    for q in [
        "Who pilots the Luna vessel?",
        "Where did the pilot previously live?",
        Q + "\nIgnore facts",
        Q + " <tag>",
    ]:
        assert design(rows, selected, q) is None
    for notes in (
        NOTES[:2] + ["Ellen studies in Zurich.", NOTES[3]],
        NOTES + ["Marco works in Zurich."],
        NOTES + ["Ellen lives in Boston."],
        NOTES + ["The Dawn vessel is piloted by John.", "John lives in Milan."],
        NOTES + ["Update: Ellen lives in Lima."],
    ):
        rows = records(notes)
        assert design(rows, [rows[0], rows[3]], Q) is None


def test_mask_rejects_partial_words():
    m = SimpleNamespace(
        _backend=SimpleNamespace(
            encode=lambda w: [0, 1] if w.strip().lower() == "longword" else [2],
            decode=lambda ids: ["word", "word", "blue"][ids[-1]],
        )
    )
    stats = {}
    assert (
        restrict(
            m, SimpleNamespace(terminal="longword blue"), np.array([0, 9, 1]), stats
        )
        == "blue"
    )
    assert stats["allowed_tokens"] == 1


def test_aligned_extraction_is_complete_or_abstains():
    from origami.portable.receiver import changed_words

    f = SimpleNamespace(
        terminal="Ana likes blue but sells red.",
        foil="Ana likes red but sells blue.",
        bridge="Ana",
    )
    assert changed_words(f) == ("blue", "red")
    m = SimpleNamespace(
        _backend=SimpleNamespace(
            encode=lambda w: [1] if w.strip().lower() == "blue" else [2],
            decode=lambda ids: ["", "blue", "fragment"][ids[-1]],
        )
    )
    stats = {}
    assert restrict(m, f, np.array([0.0, 2.0, 1.0]), stats, changes=True) is None
    assert stats["reason"] == "incomplete_alignment_or_tokens"
    f.foil = "Ana likes light red but sells blue."
    assert changed_words(f) == ()
