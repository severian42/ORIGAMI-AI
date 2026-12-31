"""Behavioral contracts for local strategy search, extraction and cold auditing."""

from dataclasses import FrozenInstanceError

import pytest

from origami import Evolve
from origami.evolve.harness import Harness


def experiment(**kw):
    return Evolve.harness(scope="toy/model/task-v1", **kw)


def verify(key, answer):
    return answer == key[-1]


def solve(prompts, tip):
    return [p[-1] if p[-1] in tip else "?" for p in prompts]


def edits(review):
    return {"general": "a", "domain": "b", "compose": "ab"}[review.role]


def discover(h, **overrides):
    settings = dict(solve=solve, edit=edits, verify=verify)
    settings.update(overrides)
    return h.discover({"p-a": "foo a", "p-b": "bar b"}, {"c-a": "fresh a"}, **settings)


def test_edit_isolation_composition_and_scope(tmp_path):
    seen = []
    h = experiment()

    def editor(r):
        assert r.inputs == ("foo a", "bar b")
        seen.append((r.role, len(r.trials)))
        with pytest.raises(FrozenInstanceError):
            r.trials[0].answers = ("cheat",)
        return edits(r)

    result = discover(h, edit=editor)
    assert seen == [("general", 1), ("domain", 1), ("compose", 3)]
    assert result.adopted and result.selected == 3 and h.strategy == "ab"
    assert h.usage == dict(cases_reserved=10, edits=3, rounds=1)
    f = tmp_path / "x.json"
    h.save(f)
    with pytest.raises(FileExistsError):
        h.save(f)
    with pytest.raises(ValueError):
        Harness.load(f, scope="wrong")
    copy = Harness.load(f, scope="toy/model/task-v1")
    assert copy.library == ("ab",) and copy.usage == h.usage
    with pytest.raises(ValueError):
        discover(copy)

    def reuse(r):
        assert r.library == ("ab",)
        return "abc"

    assert copy.discover(
        {"n-c": "next c"}, {"m-c": "another c"}, solve=solve, verify=verify, edit=reuse
    ).adopted
    assert copy.library == ("ab", "abc")
    f.write_text(f.read_text().replace("toy", "bad"))
    with pytest.raises(ValueError):
        Harness.load(f, scope="toy/model/task-v1")


def test_rejection_and_no_forced_training():
    h = experiment()
    r = discover(h, verify=lambda k, a: k != "c-a" and verify(k, a))
    assert not r.adopted and h.strategy == "" and len(r.confirmation) == 2
    with pytest.raises(ValueError):
        h.lessons({"x": "new"}, solve=solve, verify=verify)
    t = experiment()
    assert discover(t, edit=lambda _: None).confirmation == ()
    assert not discover(experiment(), verify=lambda *_: True).adopted


def test_cost_and_duplicate_exposure():
    h = experiment(budget=9)
    with pytest.raises(ValueError):
        discover(h)
    assert h.usage["cases_reserved"] == 0
    h = experiment(budget=10)
    discover(h)
    with pytest.raises(ValueError):
        h.lessons({"x": "new"}, solve=solve, verify=verify)
    with pytest.raises(ValueError):
        experiment().discover(
            {"a": "Test prompt"},
            {"b": "TEST  prompt "},
            solve=solve,
            edit=edits,
            verify=verify,
        )
    with pytest.raises(ValueError):
        experiment(budget=True)


@pytest.mark.parametrize("bad", [[], [1, 2], ["bad"], ["", ""], ("a", None), "ab"])
def test_bad_solver_fails_closed(bad):
    h = experiment()
    with pytest.raises(ValueError):
        discover(h, solve=lambda *_: bad)
    assert h.usage["cases_reserved"] == 10 and h.library == ()
    with pytest.raises(ValueError):
        discover(h)


def test_non_bool_and_reentrant_call():
    for bad in (None, 1, "yes"):
        with pytest.raises(ValueError):
            discover(experiment(), verify=lambda *_: bad)
    h = experiment()
    with pytest.raises(RuntimeError):
        discover(h, edit=lambda _: discover(h))
    assert h.usage["edits"] == 1
    assert not h.strategy


def test_isolated_lessons_and_single_use_audit(tmp_path):
    h = experiment()
    discover(h)
    ls = h.lessons(
        {"s-a": "train a", "t-z": "unverified z"}, solve=solve, verify=verify
    )
    assert len(ls) == 1 and ls[0].rescued
    assert ls[0].training_row() == {"prompt": "train a", "answer": "a"}
    with pytest.raises(ValueError):
        h.lessons({"y": "TRAIN   a"}, solve=solve, verify=verify)
    a = dict(
        cases={"new-a": "different a"},
        protected={"old-b": "protected b", "old-c": "protected c"},
        plain={"new-a": "?", "old-b": "b", "old-c": "?"},
        assisted={"new-a": "a"},
        cold={"new-a": "a", "old-b": "?", "old-c": "c"},
    )
    with pytest.raises(ValueError):
        h.audit(**{**a, "cases": {"new-a": "train a"}}, verify=verify)
    with pytest.raises(ValueError):
        h.audit(**{**a, "cold": {"new-a": "a"}}, verify=verify)

    def mutate(k, v):
        a["cold"]["old-b"] = "b"
        return verify(k, v)

    t = h.audit(**a, verify=mutate)
    assert t.recovered == ("new-a",) and t.forgotten == ("old-b",) and not t.passed
    h.save(tmp_path / "sealed")
    loaded = Harness.load(tmp_path / "sealed", scope="toy/model/task-v1")
    with pytest.raises(RuntimeError):
        loaded.audit(**a, verify=verify)
    with pytest.raises(RuntimeError):
        loaded.lessons({"y": "one more"}, solve=solve, verify=verify)


def test_cold_must_recover_real_assisted_fix():
    def check(after):
        h = experiment()
        discover(h)
        return h.audit(
            {"e-a": "task a", "e-b": "task b"},
            {"o-c": "guard c"},
            plain={"e-a": "?", "e-b": "?", "o-c": "c"},
            assisted={"e-a": "a", "e-b": "?"},
            cold=after,
            verify=verify,
        )

    assert check({"e-a": "a", "e-b": "?", "o-c": "c"}).passed
    assert not check({"e-a": "?", "e-b": "b", "o-c": "c"}).passed


def test_text_bridge_uses_bounded_edits_and_plain_inputs():
    from origami import Draft
    from origami.evolve.harness_text import TextHarness

    requests = []

    def generate(prompt, choice, left):
        requests.append((prompt, left))
        if left == 50:
            return Draft("ab", 2, prompt_tokens=6)
        return Draft(
            prompt[-1] if prompt.startswith("Guidance") else "?", 1, prompt_tokens=2
        )

    h = experiment()
    t = TextHarness(generate, answer_tokens=5, edit_tokens=50)
    r = discover(h, solve=t.solve, edit=t.edit)
    assert r.adopted and len(r.trials) == 2
    assert (
        t.calls == len(requests) == 9
        and t.output_tokens == 12
        and t.prompt_tokens == 30
    )
    assert ("foo a", 5) in requests
    edits = [p for p, n in requests if n == 50]
    assert all("fresh a" not in p for p in edits)
    assert '"answer": "b"' in edits[-1]
    for draft in (
        Draft("bad", 3, truncated=True),
        Draft("a", 60),
        Draft("<think>unfinished", 1),
    ):
        t = TextHarness(lambda *_: draft, answer_tokens=2)
        with pytest.raises(ValueError):
            t.solve(("one",), "")


def test_score_helpers_and_independent_recheck():
    import numpy as np
    from origami.evolve.harness_scores import best_for, balanced_offset

    z = np.tile([1.0, -1.0, 0.0], (9, 1))
    np.testing.assert_allclose(z + balanced_offset(z), 0, atol=1e-10)
    for bad in ([[0]], [[1, 2]], [[1, np.nan], [2, 3]]):
        with pytest.raises(ValueError):
            balanced_offset(bad)

    def combine(r):
        if r.role != "compose":
            return edits(r)
        return "".join(best_for(r, a).strategy for a in "ab")

    assert discover(experiment(), edit=combine).adopted
