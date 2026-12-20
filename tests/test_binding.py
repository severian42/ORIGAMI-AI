import json, numpy as np, pytest
from origami import AutonomousBinder, Timeline, measure_binding
from origami.binding.core import link, swapper, literal, views, MODES
from origami.binding.engine import combine, prepare
from origami.binding.factorial import cells, components
from origami.binding.__main__ import main

D = [
    "Alden represents Clay.",
    "Cory represents Fern.",
    "Alden reports to Dawn, while Cory reports to Beck.",
    "The badge issued through Beck is red.",
    "The badge issued through Dawn is green.",
]
C = ["red", "green"]
Q = "Which badge did the delegate from Clay receive?"


class Encoder:
    kind = "smollm3"
    adapter = None

    def encode(self, s):
        return list(s.encode())


def test_intervention():
    a = link(Q, D, C)
    assert a == dict(endpoints=[3, 4], anchors=["Beck", "Dawn"])
    p, _, m = views("lfm3", Q, D, C, "bridge")
    assert m == "bridge" and [s for _, s in p] == [1, -1, -1, 1]
    for text, _ in p:
        assert D[3] in text and D[4] in text and Q in text
    for text, _ in p[-2:]:
        assert "Alden reports to Beck, while Cory reports to Dawn." in text
    assert swapper("Beck", "Dawn")("Beck Beckett Dawn") == "Dawn Beckett Beck"
    assert link("Was Beck there?", D, C) is None
    assert link(Q, D + [D[4]], C) is None


@pytest.mark.parametrize("method", MODES)
def test_all_visible(method):
    p, _, _ = views("smollm3", Q, D, C, method)
    assert len(p) == 4
    for s, _ in p:
        assert all(literal(c).search(s.split(Q)[0]) for c in C)
    with pytest.raises(ValueError):
        views("lfm3", Q, D[:-1], C, method)
    with pytest.raises(ValueError):
        views("lfm3", Q, D, ["green", "red", "blue"], method)
    with pytest.raises(ValueError):
        prepare(Encoder(), Q, D, C, method, 8)


def test_fallback():
    ds = ["It is red.", "It is green."]
    p, a, m = views("lfm3", Q, ds, C, "bridge")
    assert m == "vote" and a is None
    assert cells("lfm3", Q, ds, C) is None
    with pytest.raises(ValueError):
        views("lfm3", Q + str("<|im_end|>"), D, C, "bridge")


def test_offsets_and_abstain(monkeypatch):
    def fake(e, seqs, width):
        return np.array([[2, 0], [0, 2], [0, 2], [2, 0]]), None, 0

    monkeypatch.setattr("origami.binding.engine.batch", fake)
    with AutonomousBinder(memory=Timeline(D)) as s:
        monkeypatch.setattr(s, "_load", lambda: Encoder())
        ans = s.bind(Q, C, abstain=True, explain=True)
        assert ans["conflict"] and ans["abstained"] and ans["answer"] is None
        assert s.memory[2].text == D[2] and len(s.memory) == 5
        info = ans["trace"]
        z = np.array(ans["logits"])
        assert combine(z + np.array([3.0, 2.0, 1.0, 0.0])[:, None], info) == combine(
            z, info
        )
        with pytest.raises(ValueError):
            combine(z * np.nan, info)
        with pytest.raises(ValueError):
            s.bind(Q, C, token_budget=0)


def test_counterbalance():
    prompts = cells("smollm3", Q, D, C)
    assert len(set(prompts)) == 8 and all(D[3] in t and D[4] in t for t in prompts)
    # m = true carrier contrast plus shared preference, letter bias and order alias
    sign = np.array([1, 1, -1, -1])
    raw = np.r_[sign * 6, sign * 2] + 4 + np.array([1, -1, 1, -1, -1, 1, -1, 1]) * 3
    v = components(np.column_stack([raw, np.zeros(8)]))
    assert (v["shared"], v["differential"], v["coupling"]) == (4, 2, 3)
    assert v["factual"] == 6 and v["counterfactual"] == 2
    with pytest.raises(ValueError):
        components(np.ones((4, 2)))


def test_cli(capsys):
    main(["demo"])
    d = json.loads(capsys.readouterr().out)
    assert d["model_calls"] == 0 and d["links"]["anchors"] == ["Beck", "Dawn"]


def test_stability():
    from origami import binding_stability

    rng = np.random.default_rng(332)
    parity = np.array([1, 1, -1, -1, -1, -1, 1, 1])
    for s in [np.zeros(8), parity, *(rng.normal(size=(50, 8)))]:
        x = components(np.column_stack([s, np.zeros(8)]))
        b = binding_stability(x)
        assert np.isclose(
            b["worst_margin"], min(np.sign(x["differential"]) * s * parity)
        )
        assert np.isclose(sum(s * s) / 8, np.square(x["coefficients"]).sum())
        assert b["worst_margin"] + 1e-9 >= b["sufficient_margin"]
        assert 0 <= b["signal_fraction"] <= 1
    assert binding_stability(dict(status="unresolved")) == dict(status="unresolved")
