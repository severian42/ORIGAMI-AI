from origami import CompletionEngine, BindingEngine, Timeline, audit_change
from origami.completion import MODES, retrieve
from origami.completion.bindings import fragments
from origami.completion.__main__ import main
import json, pytest

D = [
    "Alden represents Clay.",
    "Cory represents Fern.",
    "Alden serves Beck, and Cory serves Dawn.",
    "The badge for Beck is red.",
    "The badge for Dawn is green.",
]
Q = "Which badge is assigned to the representative for Clay?"


@pytest.mark.parametrize("mode", MODES)
def test_routes(mode):
    t = Timeline(D)
    a = CompletionEngine(memory=t)
    p = a.plan(Q, mode=mode)
    assert p["sources"] == a.plan(Q, ["green", "red"], mode=mode)["sources"]
    assert p["sources"] == sorted(set(p["sources"])) and len(p["spans"]) <= 3
    assert p["units"] == "bytes" and p["tokens"] == len(p["prompt"].encode())
    assert a._reader is None
    assert not CompletionEngine().plan(Q, mode=mode)["sources"]


def test_order():
    a = BindingEngine(memory=Timeline(D))
    edit = "Alden serves Dawn, and Cory serves Beck."
    x = audit_change(a, Q, 2, edit)
    assert x["before"]["sources"] == [0, 2, 3] and x["after"]["sources"] == [0, 2, 4]
    assert not x["indistinguishable"]
    assert a.memory[2] == Timeline(D)[2]
    assert D[2] in a.plan(Q)["prompt"]
    assert a.plan(Q, mode="bound_distinct")["sources"] == [0, 2, 3]
    assert fragments("Alden and Cory serve Dawn and Beck, respectively.") == [
        "Alden Dawn",
        "Cory Beck",
    ]
    assert fragments("Odd list, respectively.") == ["Odd list, respectively."]


def test_identifiers():
    docs = [
        "Port B receives the outdoor microphone.",
        "Port D receives the studio microphone.",
        "Port D has an orange cable.",
        "Port B has a white cable.",
        "Port F has a silver cable.",
    ]
    p = CompletionEngine(memory=Timeline(docs)).plan(
        "Which cable color is used for the outdoor microphone?"
    )
    assert p["path"] == [[0, 0], [3, 0]]
    assert p["selection"]["joins"] == ["port#b"]


@pytest.mark.parametrize("kind", [CompletionEngine, BindingEngine])
def test_pins(kind):
    a = kind(memory=Timeline(D))
    a.remember("Keep this.", role="user", pinned=True)
    p = a.plan(Q, k=1)
    assert p["sources"] == [5] and "partial_path" in p["flags"]
    assert a.plan(Q, at=5)["sources"] != [5]
    for kw in (dict(budget=5), dict(k=0), dict(k=True), dict(budget=-1)):
        with pytest.raises(ValueError):
            a.plan(Q, **kw)
    assert not a._reader


def test_limits():
    ids, trace = retrieve(Q, D * 12, "inverse")
    assert len(ids) <= 3 and trace["pool"] <= 24 and "bounded_pool" in trace["flags"]
    with pytest.raises(ValueError):
        retrieve(Q, D, "no-such-route")


def test_cli(capsys):
    main(["demo"])
    assert json.loads(capsys.readouterr().out)["sources"] == [0, 3, 5]
