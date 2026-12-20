"""Counterfactual controller checks without model downloads."""

from types import SimpleNamespace
import numpy as np
import pytest
from origami.portable.predictive import (
    decision,
    geometry,
    layout,
    plan,
    resolve,
    measure,
)
from origami.portable.memory import add

Q = "Which color for the Atlas clinic employee in winter?"
NOTES = [
    "The Atlas clinic employs Lucy.",
    "The Hill clinic employs Max.",
    "Lucy uses red in summer and blue in winter.",
    "Max uses blue in summer and red in winter.",
]


def fixture(notes=NOTES):
    rows = []
    for j, n in enumerate(notes):
        rows.append(add(rows, n, np.ones((3, 2, 8)), j))
    return SimpleNamespace(session=SimpleNamespace(width=8), top_k=2, _rows=rows)


def test_matched_names_and_ambiguity():
    f, bad = resolve(fixture(), Q)
    assert not bad and f.evidence == (0, 2)
    values, fact, foil, query = layout(f, Q)
    assert values == ("red", "blue") and fact[-1][0][0] == "winter"
    assert "summer" not in {w for w, _ in layout(f, Q[:-1] + " instead of summer?")[-1]}
    assert resolve(fixture(NOTES[:-1]), Q)[0] is None
    assert resolve(fixture(NOTES + ["Lucy reads books."]), Q)[0] is None
    assert resolve(fixture(), "What about the Atlas clinic and Hill clinic?")[0] is None
    assert resolve(fixture(), "Who works at the Atlas clinic?")[0] is None
    invalid = fixture([*NOTES[:3], "Max uses green in summer and red in winter."])
    assert layout(resolve(invalid, Q)[0], Q) is None


def test_projection_identifies_roles_with_presentation_noise():
    x = np.zeros((4, 3, 3, 8))
    x[:, :, 0, 0] = 1
    x[:, :, 1, 1] = 1
    x[:, :, 2, 1] = 1
    x[:, :, :, 2] = np.array([-1.0, 1.0, -1.0, 1.0])[:, None, None]
    d = geometry(x, 1, 1)
    assert d["projected"] == pytest.approx(-1)
    assert geometry(x[[2, 0, 3, 1]], 1, 1)["projected"] == pytest.approx(-1)
    assert geometry(x[:, :, [1, 0, 2]], 1, 1)["projected"] == pytest.approx(1)
    rng = np.random.default_rng(14)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert geometry(x @ q, 1, 1)["projected"] == pytest.approx(-1)


def test_two_active_margin_constraints_and_head_realization():
    h = np.array(
        [[0.0, 0.0, 10.0], [1.0, 0.0, 10.0], [0.0, 1.0, 10.0], [1.0, 1.0, 10.0]]
    )
    # First spelling must beat two rivals, including a non-winning spelling.
    W = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.1, 0.05]])
    scores = h @ W
    p = plan(h, scores, 1, 0, 0.22)
    assert p["feasible"]
    delta = np.array(p["mix"]) @ (h[1:] - h[0])
    np.testing.assert_allclose(delta, [1.25, 0.75, 0], atol=1e-7)
    z = (h[0] + delta) @ W
    assert z[0] - max(z[1:]) == pytest.approx(0.25)
    assert not plan(h, scores, 1, 0, 0.05)["feasible"]
    assert plan(h, scores, 1, 1, 0.05)["relative"] == 0
    assert not plan(h * 0 + 1, scores, 1, 0, 0.2)["feasible"]


def test_direct_sum_and_recovery():
    o = dict(
        base=1.0,
        contrast=-2.0,
        lexical=1,
        cosine=-0.3,
        projected=-0.1,
        costs=[dict(feasible=True)] * 2,
    )
    assert decision(o)["forecast"] == "harm" and decision(o)["index"] == 0
    o["lexical"] = 0
    assert decision(o)["forecast"] == "help" and decision(o)["index"] == 1
    o["contrast"] = 1.0
    assert decision(o)["forecast"] == "same" and decision(o)["index"] == 0
    assert decision(o, bounded=True)["index"] == 1
    o["costs"][1] = dict(feasible=False)
    assert decision(o, bounded=True)["index"] == 0


class Reader:
    """Capture the number of calls and provide a deterministic two-choice readout."""

    def __init__(self, positive):
        self.vocab = []
        self._backend = self
        self.layers = (1, 2, 3)
        self.calls = 0
        self.positive = positive

    def encode(self, t):
        import re

        ids = []
        for w in re.findall(r"\w+|[^\s\w]", t):
            if w not in self.vocab:
                self.vocab.append(w)
            ids.append(self.vocab.index(w))
        return ids

    def decode(self, t):
        return self.vocab[t[0]]

    def _ids(self, t, n):
        return self.encode(t)

    def _run(self, seq, measure, positions, readout):
        self.calls += 1
        h = np.zeros(9)
        h[0] = 10
        h[self.calls] = 1
        readout(h)
        z = np.zeros(len(self.vocab))
        z[self.vocab.index("blue" if self.positive else "red")] = 1
        return {k: np.ones((len(positions), 9)) for k in self.layers}, z, []


@pytest.mark.parametrize("positive", [True, False])
def test_economy_equals_full_selection(positive):
    f, _ = resolve(fixture(), Q)
    fake = Reader(positive)
    full = decision(measure(fake, f, Q))
    assert fake.calls == 4
    fake = Reader(positive)
    obs = measure(fake, f, Q, early=True)
    assert fake.calls == (1 if positive else 4)
    answer = int(obs["base"] < 0) if obs.get("early") else decision(obs)["index"]
    assert answer == full["index"]


@pytest.mark.parametrize("rounded_ok", [False, True])
def test_native_validation_rolls_back(monkeypatch, rounded_ok):
    from origami.portable import predictive

    runtime = fixture()
    m = runtime.session
    m._ids = lambda t: [1]
    m._work = dict(edits=0)
    m.work = dict(edits=0)
    m._backend = SimpleNamespace(
        project=lambda h: np.array([0.0, 1.0 if rounded_ok else -1.0])
    )

    def capture(*args, native, **kwargs):
        native.update(states=np.eye(4), cut=1, indices=[0, 1])
        return dict(
            base=2.0,
            contrast=1.0,
            lexical=-1,
            values=["red", "blue"],
            costs=[{}, dict(feasible=True, mix=[0.1, 0.0, 0.0])],
        )

    monkeypatch.setattr(predictive, "measure", capture)
    a = predictive.predict(runtime, Q, policy="reconstruct", limit=0.22)
    assert a.work["extra_heads"] == 1
    assert a.text == ("blue" if rounded_ok else "red")
    assert a.action == ("reconstruct" if rounded_ok else "preserve")
    if not rounded_ok:
        assert a.control["reason"] == "projection_failed"


def test_one_view_direct_score_matches_observation():
    f, _ = resolve(fixture(), Q)
    fake = Reader(True)
    one = measure(fake, f, Q, single=True)
    assert fake.calls == 1
    full = measure(Reader(True), f, Q)
    assert one["cosine"] == pytest.approx(full["first_view"])
