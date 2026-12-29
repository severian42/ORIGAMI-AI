"""Deterministic investigator and lesson handoff. No model downloads."""

import json
import pytest
from origami import Investigator
from origami.api import Investigator as API
from origami.evolve import Investigator as EVOLVE
from origami.cli import main


def table():
    return {
        "inner": {"common": [4], "missing": [], "dup": [3, 3]},
        "outer": {"common": [4], "missing": [8], "dup": [3, 3]},
        "exists": {"common": [4], "missing": [], "dup": [3]},
    }


def test_exact_values_and_bypass():
    assert Investigator is API is EVOLVE
    original = table()
    x = Investigator(original)
    original["inner"]["missing"].append(21)
    copy = x.predictions("missing")
    copy["outer"][0] = 33
    assert x.predictions("missing") == dict(outer=[8], inner=[], exists=[])
    assert x.contrast("inner", "outer").key == "missing"
    resolved = x.run(lambda k: table()["inner"][k])
    assert resolved.rule == "inner" and resolved.spent == 2
    assert x.spent == 0 and x.status == "needs_evidence"
    assert x.observe("missing", [99]).status == "contradiction"
    assert x.observe("missing", [8]).rule == "outer"
    assert x.observe("missing", [8]).observe("dup", [3]).status == "contradiction"
    with pytest.raises(ValueError):
        x.observe("dup", [3]).observe("dup", [3])


def test_ambiguous():
    x = Investigator({"a": {"k": 1}, "b": {"k": 1}})
    assert x.status == "ambiguous" and x.ask() is None and x.rule is None
    assert x.run(lambda k: pytest.fail("should not query")).spent == 0


@pytest.mark.parametrize("value", [True, 1, "1", None, [], [1], [True]])
def test_type_separation(value):
    x = Investigator(
        {str(i): {"test": v} for i, v in enumerate([True, 1, "1", None, [], [1], [True]])}
    )
    assert x.ask().outcomes == 7
    y = x.observe("test", value)
    assert len(y.survivors) == 1
    assert json.dumps(y.predictions("test")[y.rule]) == json.dumps(value)


def test_exact_budget_and_worst_case():
    p = table()
    for i, row in enumerate(p.values()):
        row["all"] = i
    c = dict(common=1, missing=1, dup=1, all=4)
    assert Investigator(p, costs=c).ask().key == "all"
    x = Investigator(p, costs=c, budget=1)
    assert x.ask().key == "dup" and x.ask().separated_pairs == 2
    assert x.observe("dup", [3, 3]).status == "budget_exhausted"
    with pytest.raises(ValueError):
        x.observe("all", 1)
    for y in (Investigator(p, max_queries=0), Investigator(p, budget=0)):
        assert y.run(lambda key: 0).status == "budget_exhausted"
        assert y.contrast("inner", "outer") is None


@pytest.mark.parametrize("bad", [False, 0, -1, 1.1])
def test_cost(bad):
    with pytest.raises(ValueError):
        Investigator(table(), costs=dict(common=bad, missing=1, dup=2))


def test_failure_charges_once_and_stops():
    for fn, status in [
        (lambda _: 1 / 0, "reader_error"),
        (lambda _: float("nan"), "invalid_answer"),
    ]:
        x = Investigator(table()).run(fn)
        assert x.spent == 1 and x.status == status and x.rule is None
        assert x.run(fn) is x
        assert x.report()["trace"][0]["failure"] == status


@pytest.mark.parametrize(
    "p",
    [
        {},
        {"a": {}},
        {"a": {"q": 1}, "b": {"p": 0}},
        {"a": {"p": 1.0}},
        {"a": {"q": [[[1]]]}},
        {"a": {"q": "x" * 1025}},
    ],
)
def test_malformed(p):
    with pytest.raises(ValueError):
        Investigator(p)


def test_teaching_pair():
    x = Investigator(table())
    args = ("missing", "inner", "outer")
    kwargs = dict(pair="trial", prompts=["Required", "Optional"])
    rows = x.teaching_pair(*args, **kwargs, replies=([], [8]))
    assert rows == [
        dict(prompt="Required", answer="[]", pair="trial"),
        dict(prompt="Optional", answer="[8]", pair="trial"),
    ]
    for replies in (([8], []), ([], []), (None, [8]), ([1],)):
        with pytest.raises(ValueError):
            x.teaching_pair(*args, **kwargs, replies=replies)
    assert x.spent == 0


def test_lists_and_cli(capsys, tmp_path):
    initial = [dict(a=[1, 0, 1], b=[1, 0, 1], y=[1, 1, 0, 1, 1])]
    x = Investigator.lists(initial)
    assert x.candidate() is None and len(x.survivors) == 20
    out = x.run(lambda xs: [v for v in xs[1] for _ in range(max(1, xs[0].count(v)))])
    assert out.spent == 7 and out.rule == "b/input/max(1, Q)"
    assert "max(1, a.count(key))" in out.candidate()
    y = Investigator.lists([dict(a=[2], b=[3], y=[8])])
    assert y.status == "contradiction" and y.candidate() is None
    with pytest.raises(ValueError):
        Investigator.lists([dict(a=[False], b=[1], y=[1])])
    assert main(["investigate", "demo"]) == 0
    assert json.loads(capsys.readouterr().out)["rule"] == "keep"
    f = tmp_path / "data.json"
    f.write_text(json.dumps(initial))
    assert main(["investigate", "lists", str(f)]) == 0
    assert json.loads(capsys.readouterr().out)["next_input"] == [[0], [1]]
    assert main(["investigate", "lists", str(f), "--budget", "0"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "budget_exhausted"


def test_all_emitters_match_closed_grammar():
    from origami.evolve.list_rules import _emit, _predict, _ORDERS, _COUNTS
    from itertools import product

    for rule in product(range(2), range(len(_ORDERS)), range(len(_COUNTS))):
        # The emitter interpolates only fixed, developer-defined grammar constants.
        env = {}
        exec(_emit(rule), env)
        for x in [([0, 1, 1, 0], [2, 0, 1]), ([2, 2], [0, 1]), ([2, 2], [2, 2])]:
            assert env["run"](*x) == _predict(rule, x)


def test_investigator_guide():
    from pathlib import Path
    guide = Path(__file__).resolve().parents[1] / "docs" / "INVESTIGATOR.md"
    snippets = guide.read_text(encoding="utf-8").split("~~~python\n")[1:]
    assert len(snippets) == 2
    for chunk in snippets:
        exec(compile(chunk.split("~~~")[0], str(guide), "exec"), {})
