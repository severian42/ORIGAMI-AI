import json
import numpy as np
import pytest
from origami import Timeline, InferenceEngine
from origami.free.__main__ import main, DEMO
from origami.free.readout import corrections
from origami.free.context import Planner
from origami.free.cache import boundary
from origami.compiler import Compiler


def test_no_profile(monkeypatch):
    monkeypatch.setattr(
        Compiler, "load", lambda *a: pytest.fail("loaded trained profile")
    )
    with InferenceEngine(memory=Timeline(DEMO["documents"]), k=2) as engine:
        assert engine._reader is None
        p = engine.plan(DEMO["question"])
        assert p["sources"] == [0, 1] and p["links"][0][2] == ["mira"]
        assert (
            engine.plan(DEMO["question"], ["Lima", "Oslo"])["sources"] == p["sources"]
        )
        assert engine._reader is None
        with pytest.raises(ValueError):
            engine.ask("q")


def test_counterfactual():
    docs = DEMO["documents"].copy()
    docs[0] = docs[0].replace("Mira", "Ravi")
    with InferenceEngine(memory=Timeline(docs), k=2) as app:
        assert app.plan(DEMO["question"])["sources"] == [0, 2]


def test_versions(tmp_path):
    log = Timeline()
    a = log.add("The case owner is Eli.", role="user")
    b = log.add("The case owner is Bea.", role="user", replaces=a)
    log.add("The case owner is Lee.", role="user", replaces=b)
    assert list(log.view(at=1)) == [0] and list(log.view(at=2)) == [1]
    assert list(log.view()) == [2] and list(log.view(history=True)) == [0, 1, 2]
    path = tmp_path / "history"
    log.save(path)
    assert Timeline.load(path).view(history=True) == log.view(history=True)
    with pytest.raises(FileExistsError):
        log.save(path)
    with pytest.raises(ValueError):
        log.add("Different", role="assistant", replaces=2)
    with pytest.raises(ValueError):
        log.add("New", role="user", replaces=0)
    with pytest.raises(ValueError):
        log.view(at=4)


def test_multiple_scales():
    memory = Timeline([" ".join(["noise"] * 136 + ["The clerk holds the key."])])
    p = Planner(memory).plan("Which clerk holds the key?", k=1)
    assert p["spans"] == [[0, 2]] and p["total_spans"] == 3
    assert memory[0].text.startswith("noise")
    assert p["tokens"] == len(p["prompt"].encode()) and p["units"] == "bytes"


def test_budget_and_pins():
    with InferenceEngine(context=128) as app:
        app.remember("Keep this instruction.", pinned=True)
        app.remember("x" * 160)
        assert app.plan("x?")["sources"] == [0]
        with pytest.raises(ValueError, match="Pinned"):
            app.plan("x?", budget=8)
        with pytest.raises(ValueError, match="exceed"):
            app.plan("x?", budget=1)
        with pytest.raises(ValueError, match="Full"):
            app.plan("x?", mode="full")
        with pytest.raises(ValueError):
            app.remember("<|im_start|>")


def test_conflict():
    log = Timeline(
        [f"Meeting for the project will be in {s}." for s in ["Milan", "Lima", "Tokyo"]]
    )
    p = Planner(log)
    a = p.plan("Where is the meeting for the project now?", k=1)
    b = p.plan("Where was the meeting for the project originally?", k=1)
    assert a["sources"] == [2] and b["sources"] == [0]
    assert "competing_versions" in a["flags"]
    assert p.plan("What is never true?", k=2)["flags"]


def test_feedback():
    for a, b in (([1, 2, 7], [0, 3, 4]), ([2, 2], [0, 0]), ([3, 2], [3, 2])):
        x = corrections(a, b)
        assert 0 <= x["alpha"] <= 0.5
        assert (
            np.linalg.norm(np.array(x["feedback"]) - b)
            <= 0.5 * np.linalg.norm(np.asarray(b) - np.mean(b)) + 1e-8
        )
        shifted = corrections(np.array(a) + 3, np.array(b) + 4)
        np.testing.assert_allclose(
            np.array(shifted["feedback"]) - 4, x["feedback"], atol=1e-8
        )
    with pytest.raises(ValueError):
        corrections([1, np.nan], [1, 2])


def test_prefix_boundary():
    class Dummy:
        def encode(self, x):
            return [1, 2, 3, 4]

    assert boundary(Dummy(), "before q", "q", [1, 2, 7, 8]) == 2
    assert boundary(Dummy(), "before q", "q", [1, 2, 3, 4]) == 3
    assert boundary(Dummy(), "hello", "absent", [1]) == 0


@pytest.mark.parametrize(
    "opts",
    [
        dict(feedback=True),
        dict(cache="prefix"),
        dict(token_budget=1),
        dict(max_tokens=0),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError):
        InferenceEngine().ask("Q", **opts)


def test_demo(capsys):
    main(["demo"])
    assert json.loads(capsys.readouterr().out)["sources"] == [0, 1]
    with pytest.raises(SystemExit):
        main(["ask", "unknown.file"])


def test_scope_snapshot_and_no_scored_alternatives():
    from origami import ScopedEngine

    log = Timeline(
        [
            "The Orion team works in Oxford.",
            "The Orion team works in Boston.",
            "The Leo team works in Austin.",
        ]
    )
    with ScopedEngine(memory=log) as engine:
        a = engine.plan("Where does the Orion team work currently?")
        assert a["mode"] == "scope" and a["sources"] == [1]
        assert "Boston" in a["prompt"] and "Oxford" not in a["prompt"]
        assert engine.plan("Where did the Orion team work initially?")["sources"] == [0]
        assert engine.plan("Where does the Orion team work currently?", history=True)[
            "sources"
        ] == [0, 1, 2]
        engine.remember("The Orion team may work remotely.")
        assert (
            engine.plan("Where does the Orion team work currently?")["mode"] == "auto"
        )


def test_scope_refuses_negation_and_ambiguous_time():
    from origami.free.scope import version_focus

    log = Timeline(
        [
            "The courier company never goes to Oxford.",
            "The courier company never goes to Cork.",
        ]
    )
    assert version_focus(log.view(), "Where does the courier company go now?") is None
    assert (
        version_focus(log.view(), "Compare the courier company initially and now.")
        is None
    )


def test_frozen_bank_budget_and_eviction():
    from origami.free.cache import PrefixBank
    from types import SimpleNamespace

    e = SimpleNamespace(mx=SimpleNamespace(array=type("Array", (), {})))
    c = PrefixBank(e, 10)
    x = SimpleNamespace(nbytes=7, state=[1, 2])
    c.save((1,), [x])
    x.state[1] = 9
    assert c._saved[(1,)][0][0][1] == 2
    c.save((2,), [x])
    assert list(c._saved) == [(2,)] and c.bytes == 7
    c.save((3,), [x, x])
    assert list(c._saved) == [(2,)]
    c.clear()
    assert not c._saved and c.bytes == 0


def test_portable_tokenizer():
    app = InferenceEngine()
    app.remember("A record")
    p = app.plan("query", encode=lambda t: t.split())
    assert p["tokens"] == len(p["prompt"].split()) and p["units"] == "tokens"


def test_chat_never_commits_failed_turns(monkeypatch):
    app = InferenceEngine()
    monkeypatch.setattr(app, "ask", lambda *a, **kw: dict(answer=None))
    app.chat("Test")
    assert len(app.memory) == 0
    monkeypatch.setattr(app, "ask", lambda *a, **kw: dict(answer="reply"))
    app.chat("Test")
    assert [x.role for x in app.memory.view().values()] == ["user", "assistant"]
