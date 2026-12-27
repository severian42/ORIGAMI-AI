from dataclasses import replace
import numpy as np
import pytest
from origami import BindingConfig, binding_contrast, score_bindings, verify_binding
from origami.evolve.binding import _screen, _inputs, _best, _schedule, _development


def event(k, a="L", b="R"):
    return dict(
        key=k,
        rows=[
            dict(prompt=f"{k} event {i}", answer=x)
            for i, x in enumerate([a, b, b, a] * 2)
        ],
    )


def rows():
    return [dict(prompt=f"{i} copy", answer=str(i)) for i in range(4)]


def test_axes():
    rng = np.random.default_rng(47)
    a, b, c, d = rng.normal(size=(4, 19))
    h = np.stack([a + s * b + t * c + s * t * d for s in (1, -1) for t in (1, -1)])
    np.testing.assert_allclose(binding_contrast(h), d)
    np.testing.assert_allclose(binding_contrast(h[[2, 3, 0, 1]]), -d)
    np.testing.assert_allclose(binding_contrast(h - h[:1]), d)
    np.testing.assert_allclose(binding_contrast(np.stack([h, h])), [d, d])
    for invalid in (
        np.ones(4),
        np.zeros((2, 3)),
        np.full((4, 1), np.nan),
        np.empty((4, 0)),
    ):
        with pytest.raises(ValueError):
            binding_contrast(invalid)


def test_table_and_guard():
    e = [event("a")]
    answers = list("LRRLLRRL")
    wrong = answers[:]
    wrong[4] = None
    r = score_bindings(e, wrong)
    assert (r["exact"], r["complete"], r["quartets"], r["reversals"]) == (7, 0, 1, 3)
    guard = list("0123")
    assert _screen(e, rows(), wrong + guard, answers + guard)["passed"]
    assert not _screen(e, rows(), wrong + guard, answers + list("0129"))["passed"]
    assert not _screen(e, rows(), wrong + [None] * 4, answers + guard)["passed"]
    assert not _screen(e, rows(), answers + guard, answers + guard)["passed"]
    with pytest.raises(ValueError):
        score_bindings(e, answers[:-1])
    e[0]["rows"][3]["answer"] = "Q"
    with pytest.raises(ValueError):
        score_bindings(e, answers)


def test_validity():
    a, b = event("red"), event("blue", "M", "N")
    _inputs([a, b], [event("test")], rows())
    for q in (event("Red"), event("BLUE ")):
        with pytest.raises(ValueError):
            _inputs([a, b], [q], rows())
    c = event("extra")
    c["rows"][2]["prompt"] = "  RED   event 2 "
    with pytest.raises(ValueError):
        _inputs([a, b], [c], rows())
    for kw in (
        dict(tap=6),
        dict(depth=2),
        dict(seed=-1),
        dict(steps=True),
        dict(weight=True),
        dict(weight=np.nan),
        dict(lr=float("inf")),
        dict(mode="other"),
    ):
        with pytest.raises(ValueError):
            BindingConfig(**kw)


def test_same_budgets():
    data = [event("u"), event("v", "A", "B"), event("w", "C", "D")]
    c = BindingConfig(steps=16)
    batches = _schedule(c, data, 3)
    for mode in ("ce", "mean", "point", "output", "wrong"):
        assert _schedule(replace(c, mode=mode), data, 3) == batches
    for batch in batches:
        assert len(batch) == len(set(batch)) == 10
        assert max(batch[:8]) < 12 <= min(batch[8:]) and max(batch) < 15
    with pytest.raises(ValueError):
        _schedule(replace(c, mode="wrong"), [event("a"), event("b")], 3)
    h = [_development([True] * 7 + [False])]
    h += [_development([True] * 8)] * 2
    assert _best(h) == 1
    with pytest.raises(ValueError):
        _development([True] * 7)


def test_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_binding(tmp_path)


def test_screen_restores_when_guard_fails(tmp_path):
    from origami import BindingLearner

    class TestLearner(BindingLearner):
        def reset(self):
            self.attached = False
            return self

        def load_candidate(self, folder):
            self.attached = True
            raise ValueError("Mismatch in check")

    obj = object.__new__(TestLearner)
    with pytest.raises(ValueError, match="Mismatch"):
        obj.screen(tmp_path, [event("x")], guards=rows())
    assert not obj.attached


def test_invariant_bound_and_cross_layout():
    rng = np.random.default_rng(335)
    m = rng.standard_normal((700, 8))
    center = m.mean(1)
    bound = center - np.sqrt(0.875 * ((m - center[:, None]) ** 2).sum(-1))
    assert np.all(bound <= m.min(1) + 1.0e-12)
    diverse = rng.normal(size=(50, 2, 4, 32))
    D = binding_contrast(diverse)
    edits = np.array([1, -1, -1, 1])[None, None, :, None] * D[:, :, None, :]
    np.testing.assert_allclose(binding_contrast(diverse - edits), 0, atol=1e-13)
    np.testing.assert_allclose(binding_contrast(diverse - 2 * edits), -D, atol=1e-13)
    np.testing.assert_allclose(
        binding_contrast(diverse - edits + edits[:, ::-1]), D[:, ::-1], atol=1e-13
    )


def test_event_contract_accepts_unseen_labels():
    assert (
        score_bindings([event("a", "red", "blue")], ["red", "blue", "blue", "red"] * 2)[
            "complete"
        ]
        == 1
    )
    with pytest.raises(ValueError):
        score_bindings([event("a", "red", "red")], ["red"] * 8)


def test_binding_profile():
    from origami import binding_profile

    e = [event("x")]
    for answer, key, sign in (
        ("LRRLLRRL", "assignment_question", 1),
        ("RLLRRLLR", "assignment_question", -1),
        ("LLRRRRLL", "layout_assignment", 1),
        ("LLLLLLLL", "constant", 1),
        ("LLRRLLRR", "assignment", 1),
    ):
        r = binding_profile(e, list(answer))
        assert sum(r["energy"].values()) == r["energy"][key] == 1
        assert r["mean"][key] == sign
    r = binding_profile(e, [None, "R", "R", "L", "L", "R", "R", "L"])
    assert r["valid"] == 0.875 and sum(r["energy"].values()) == 0.875
