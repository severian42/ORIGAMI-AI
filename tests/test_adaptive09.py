import json, inspect
import numpy as np
import pytest
from origami import AdaptiveInference
from origami.adaptive import engine
from origami.adaptive.__main__ import main
from origami.adaptive.policy import fit, estimate, allocate, forecast
from origami.adaptive.engine import inputs, plan, profile

R = dict(
    question="Which badge did the delegate from Clay receive?",
    documents=[
        "Alden represents Clay.",
        "Cory represents Fern.",
        "Alden reports to Dawn, while Cory reports to Beck.",
        "The badge issued through Beck is red.",
        "The badge issued through Dawn is green.",
    ],
    choices=["red", "green"],
)


class Reader:
    kind = "smollm3"
    adapter = None

    def encode(self, s):
        return list(s.encode())


def test_allocator():
    t = [
        dict(priority=[0, 0.6]),
        dict(priority=[0.3, 0.2]),
        dict(priority=[-0.1, -0.5]),
        dict(priority=[0.2, 0.1]),
    ]
    assert allocate(t, 3) == [2, 1, 0, 1]
    assert allocate(t, 4, True) == [2, 1, 1, 1]
    assert allocate(t, 0) == [0] * 4
    with pytest.raises(ValueError):
        allocate(t, -1)
    assert not {"extra", "tail", "outcome", "label", "key", "target"} & set(
        inspect.signature(engine.decide).parameters
    )


@pytest.mark.parametrize("model", ["smol", "lfm"])
@pytest.mark.parametrize("policy", ["orig", "basic", "heuristic", "confidence"])
def test_live_budget(monkeypatch, model, policy):
    events = []

    def fake(e, sequences, width):
        events.append(("read", len(sequences)))
        return np.zeros((len(sequences), 8)), None, 0.0

    orig = engine.decide

    def gate(*args):
        events.append(("choose", 0))
        return orig(*args)

    monkeypatch.setattr(engine, "batch", fake)
    monkeypatch.setattr(engine, "decide", gate)
    with AdaptiveInference(model, context=1024, policy=policy) as s:
        s._reader = Reader()
        r = s.solve_many([R] * 4, max_followups=1, explain=True)
        assert events[:2] == [("read", 8), ("choose", 0)]
        assert r["views"] == 8 + 2 * r["followups"] == sum(x[1] for x in events)
        assert len(events) == 2 + r["followups"] and r["followups"] <= 1
        assert r["tokens"] == sum(x["tokens"] for x in r["results"])
        assert s.solve(**R, allow_followup=False)["views"] == 2
        with pytest.raises(ValueError):
            s.solve_many([R], max_followups=2)
    assert s._reader is None


def test_masked_action():
    x = dict(
        question="Was it Clay or Fern?",
        choices=["Clay", "Fern"],
        documents=["Clay had the red one.", "Fern had the blue one."],
    )
    p = plan(Reader(), x, "entity", 1024)
    assert not p["can_edit"]
    for m in ["orig", "basic", "confidence"]:
        _, a = engine.decide(
            [x], [p], [dict(aligned=[1, -0.5])], profile("lfm", m), 1, True
        )
        assert a == [1]


def test_numerical():
    x = np.array([[1, 2], [1, 2], [1, 2]])
    y = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 0, 0], [1, 0, 0, 1, 0]])
    a = estimate(x[0], fit(x, y, 4))
    assert np.isclose(a["trust"], 1 / 3)
    assert max(a["harm"]) <= a["trust"]
    assert max(a["fix"]) <= 1 - a["trust"]
    with pytest.raises(ValueError):
        forecast(R, [np.inf, 3], None, profile("smol", "orig"))


def test_contract(capsys):
    with pytest.raises(ValueError):
        inputs(dict(R, choices=["red"]))
    with pytest.raises(ValueError):
        plan(Reader(), R, "entity", 8)
    with pytest.raises(ValueError):
        AdaptiveInference("unknown")
    main(["demo"])
    assert json.loads(capsys.readouterr().out)["maximum_views"] == 4
