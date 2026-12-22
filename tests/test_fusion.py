"""No downloads or model needed for the controller regression suite."""

import json
import numpy as np
import pytest
from origami import EvidenceSession, EvidenceIntegrator
from origami.evolve import prepare
from origami.cli import main


def test_teaching_rows(tmp_path, capsys):
    rows = [
        dict(prompt=f"Surface number {i}?", answer=str(i % 2), pair=i // 2)
        for i in range(128)
    ]
    base = prepare(rows, pair="pair")
    larger = prepare(rows, pair="pair", teaching_rows=36)
    assert len(base["lessons"]) == 8
    assert len(larger["lessons"]) == 36
    for key in ("test", "validation", "calibration", "anchors"):
        assert base[key] == larger[key]
    assert larger["lessons"] + larger["discover"] == base["lessons"] + base["discover"]
    assert len({r["pair"] for r in larger["lessons"]}) == 18
    for bad in (3, False, 1.0, 72, 0):
        with pytest.raises(ValueError, match="teaching_rows"):
            prepare(rows, pair="pair", teaching_rows=bad)
    src = tmp_path / "source.json"
    src.write_text(json.dumps(rows))
    out = tmp_path / "lesson.json"
    assert (
        main(
            [
                "evolve",
                "prepare",
                str(src),
                "--pair",
                "pair",
                "--out",
                str(out),
                "--teaching-rows",
                "36",
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["lessons"] == larger["lessons"]
    assert "Teaching 36 rows" in capsys.readouterr().out


def easy():
    x = np.tile([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], (12, 1))
    y = ["left", "right", None] * 12
    return EvidenceIntegrator().fit(x, ["left", "right", "left"] * 12, y)


def test_veto_and_two_refusals():
    c = easy()
    x = [[1.0, 0.0]]
    for k in ["adaptive", "evolve", "frozen", "additive", "interaction", "mix"]:
        assert c.decide(x, ["left"], blocked=[True], policy=k)[0].answer is None
        assert c.decide(x, ["left"], routed=[False], policy=k)[0].answer is None
        assert c.decide([[0.0, 1.0]], [None], policy=k)[0].reason == "both deferred"
    r = c.decide(x, ["left"], policy="frozen")[0]
    assert r.answer == "left"
    assert r.restrict(evolve=None, frozen=None).answer is None
    assert r.restrict(evolve=None, frozen="right").answer is None
    assert r.restrict(evolve="left", frozen=None) == r
    assert (
        r.restrict(evolve=None, frozen=None)
        .restrict(evolve="left", frozen="left")
        .answer
        is None
    )
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False))["action"] == "answer"


def test_context_changes_vote_effect():
    x = np.tile([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]], (20, 1))
    v = ["a", "b", "a", "b"] * 20
    y = ["a", None, None, "b"] * 20
    c = EvidenceIntegrator().fit(x, v, y)
    r = c.decide(x[:4], v[:4], policy="interaction")
    assert r[0].scores["vote_effect"]["a"] > r[2].scores["vote_effect"]["a"]
    for i, ans in enumerate(r):
        masked = c.decide(x[i : i + 1], [None], policy="interaction")[0]
        for label, effect in ans.scores["vote_effect"].items():
            assert effect == pytest.approx(
                ans.scores["labels"][label] - masked.scores["labels"][label]
            )


def test_fit_and_input_guards():
    c = easy()
    with pytest.raises(RuntimeError):
        c.fit([], [], [])
    for x in ([[0.0]], [[0.0, np.nan]], [], [[True, False]]):
        with pytest.raises(ValueError):
            c.decide(x, ["left"])
    with pytest.raises(ValueError):
        c.decide([[0.0, 0.0]], ["left"], blocked=[1])
    with pytest.raises(ValueError):
        c.decide([[0.0, 0.0]], ["left"], policy="bogus")
    with pytest.raises(ValueError):
        EvidenceIntegrator(false_cost=float("nan"))
    with pytest.raises(ValueError, match="groups"):
        EvidenceIntegrator().fit(
            np.eye(8), [None] * 8, ["a", "b"] * 4, groups=["x"] * 8
        )
    assert c.decide([[1.0, 0.0]], ["bogus"], policy="evolve")[0].answer is None


def test_missing_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        with EvidenceSession(tmp_path, tmp_path):
            pass
    with EvidenceSession(tmp_path, tmp_path, on_error="review") as session:
        result = session.decide(["private request"])[0]
        assert (
            result.answer is None and result.warning and "private" not in result.warning
        )
        with pytest.raises(ValueError):
            session.decide([""])
    with pytest.raises(RuntimeError):
        session.decide(["input"])


def test_truncated_adapter(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from origami.evolve.fold import Fold

    fold = object.__new__(Fold)
    path = tmp_path / "fold.safetensors"
    path.write_bytes(b"broken")
    fold.count = 1
    with pytest.raises(ValueError, match="truncated"):
        fold.load(path)


def test_joint_information_positive_control():
    # Two steady labels. For the rarer mismatched inputs, only review is correct.
    x = [[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]] * 15
    v = ["a", "b", "a", "b", "a", "b"] * 15
    y = ["a", None, None, "b", "a", "b"] * 15
    model = EvidenceIntegrator().fit(x, v, y)

    def predict(k):
        return [
            r.answer
            for r in model.decide(
                [[0.9, 0], [0.9, 0], [-0.9, 0], [-0.9, 0]], v[:4], policy=k
            )
        ]

    assert predict("adaptive") == predict("interaction") == y[:4]
    assert predict("frozen") != y[:4] and predict("evolve") != y[:4]


def test_session_selective_scope_and_cleanup(monkeypatch):
    import origami.evolve
    import origami.portable.session
    from types import SimpleNamespace
    from contextlib import contextmanager

    called = []

    @contextmanager
    def skill(*args, **kw):
        def decide(prompts):
            assert all(p.endswith("!") for p in prompts)
            return [{"routed": p != "a0!", "answer": p[0]} for p in prompts]

        try:
            yield SimpleNamespace(config=SimpleNamespace(selective=True), decide=decide)
        finally:
            called.append("skill")

    @contextmanager
    def base(*args, **kw):
        def states(texts, *, layer, pooled):
            assert layer == 3 and pooled
            return [[int(t.startswith("a")), int(t.startswith("b"))] for t in texts]

        try:
            yield SimpleNamespace(layers=(1, 3, 5), states=states)
        finally:
            called.append("base")

    monkeypatch.setattr(origami.evolve, "load_verified", skill)
    monkeypatch.setattr(origami.portable.session, "from_pretrained", base)
    with EvidenceSession("local", "approved", template="{text}!") as pipeline:
        examples = [(f"{c}{i}", c) for i in range(1, 11) for c in ("a", "b")]
        pipeline.fit(examples, groups=[t[1:] for t, _ in examples])
        a, b = pipeline.decide(["a0", "b0"])
        assert a.answer is None and not a.routed
        assert b.answer == "b" and b.layer == 3
    assert called == ["base", "skill"]
