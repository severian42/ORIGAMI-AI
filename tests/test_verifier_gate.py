"""Independent verifier confirmation and deployment boundaries."""

import pytest
from origami import ConsensusGate
from origami.evolve import prepare, omni_lesson, validate


def test_cost_and_skip():
    gate = ConsensusGate()
    a = ["ok"] * 4
    g = list("abcd")
    report = gate.confirm(
        a, a, ["no", "no", "ok", None], [None, "ok", "ok", "ok"], groups=g
    )
    assert report["corrected"] == report["broken"] == report["missing_votes"] == 1
    assert not gate.enabled
    assert not gate.decide(["ok"], ["ok"], verify=lambda _: pytest.fail())[0]["queried"]
    with pytest.raises(RuntimeError):
        gate.confirm(a, a, a, a, groups=g)
    with pytest.raises(ValueError):
        gate.decide(a, a, groups=g)


def test_real_veto_and_group_stability():
    a = ["ok"] * 4
    g = list("abcd")
    for truth, cost in [([None, "ok", "ok", "ok"], 0), ([None, None, "ok", "ok"], 0.5)]:
        gate = ConsensusGate(probe_cost=cost)
        gate.confirm(a, a, ["no", "no", "ok", "ok"], truth, groups=g)
        assert not gate.enabled
    gate = ConsensusGate()
    gate.confirm(a, a, ["no", "no", "ok", "ok"], [None, None, "ok", "ok"], groups=g)
    assert gate.enabled

    def verify(ids):
        assert ids == (0, 3)
        return ["no", None]

    rows = gate.decide(
        a, ["ok", "no", "ok", "ok"], verify=verify, blocked=[False, False, True, False]
    )
    assert [v["reason"] for v in rows] == ["veto", "no agreement", "blocked", "no vote"]
    assert [v["answer"] for v in rows] == [None, None, None, "ok"]


def test_disjoint_families():
    validate(omni_lesson())
    data = [
        dict(
            prompt=f"Topic{j//4} case{j} value{k}",
            pair=str(j),
            source=j // 4,
            answer=str(k),
        )
        for j in range(64)
        for k in range(2)
    ]
    lesson = prepare(data, pair="pair", family="source")
    seen = set()
    for group in (
        lesson["test"]["target"],
        lesson["validation"]["target"],
        lesson["lessons"],
        lesson["discover"],
        lesson["calibration"],
    ):
        keys = {row["prompt"].split()[0] for row in group}
        assert not keys & seen
        seen.update(keys)
    assert len(seen) == 16
    data[0]["source"] = 55
    with pytest.raises(ValueError, match="share a family"):
        prepare(data, pair="pair", family="source")


def test_choices_and_budget():
    from test_calibration import Fixture
    from origami.portable import Session
    from origami.learning.generative import GenerationSettings, encode_rows

    m = Session(Fixture())
    result = m.score_choices("yes", (" y", " n", " pass", " fail"))
    assert result["choice"] == " n" and m.work["prefills"] == 1
    assert sum(c["conditional"] for c in result["candidates"]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m.score_choices("yes", (" y", " n", " y"))
    assert m.work["prefills"] == 1

    class Tokenizer:
        eos_token_id = -1

        def encode(self, text, **kwargs):
            return list(range(len(text)))

    with pytest.raises(
        ValueError, match=r"test.target row 1.+response including stop=7.+budget=2"
    ) as e:
        encode_rows(
            Tokenizer(),
            [dict(prompt="private", answer="secret")],
            set(),
            GenerationSettings(tokens=2),
            4,
            panel="test.target",
        )
    assert "secret" not in str(e.value) and "private" not in str(e.value)


def test_confirmation_checks_real_transfer():
    import numpy as np
    from origami import EvidenceIntegrator

    x = np.tile([[1.0, 0.0], [-1.0, 0.0]], (8, 1))
    labels = ["yes", "no"] * 8
    groups = [f"topic{i//2}" for i in range(16)]
    fresh = [f"other{i//2}" for i in range(16)]

    def fit():
        return EvidenceIntegrator().fit(x, labels, labels, groups=groups)

    # Both look perfect on fitting folds. Switch the cue at unchanged vote quality.
    receiver = fit()
    assert receiver.selected == "frozen"
    with pytest.raises(ValueError, match="disjoint"):
        receiver.confirm(-x, labels, labels, groups=groups)
    report = receiver.confirm(-x, labels, labels, groups=fresh)
    assert report["selected"] == "evolve" and report["broken"] == 16
    assert [d.answer for d in receiver.decide(-x, labels)] == labels
    with pytest.raises(RuntimeError):
        receiver.confirm(x, labels, labels, groups=fresh)
    # Reverse the nuisance. The challenger must also be able to win.
    report = fit().confirm(x, labels[::-1], labels, groups=fresh)
    assert report["selected"] == "frozen" and report["corrected"] == 16
    assert fit().confirm(x, labels, labels, groups=fresh)["selected"] == "evolve"


def test_remap_and_omni_template():
    from origami.evolve import omni_prompt
    from origami.portable.session import Session
    from test_calibration import Fixture

    assert omni_prompt("hello").endswith("<think></think>")
    with pytest.raises(ValueError):
        omni_prompt(omni_prompt("never twice"))
    m = Session(Fixture())
    r = m.score_consensus(
        lambda order: " ".join(order), ["yes", "no"], tokens=[" y", " n"]
    )
    assert r["first"] != r["second"] and r["answer"] is None
    assert m.work["prefills"] == 2
    with pytest.raises(ValueError):
        m.score_consensus(lambda order: "yes", ["yes", "no"])
