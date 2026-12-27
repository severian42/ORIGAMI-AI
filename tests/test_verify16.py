"""CPU-only algebra, alignment, risk and audit regressions for NEXUS 1.6."""

import copy
import numpy as np
import pytest
from origami import RelationalVerifier
from origami.evolve.intrinsic_verify import (
    _views,
    _coordinates,
    _signals,
    _restriction,
    _fit_policy,
    _validate,
    _core,
    _vote,
    _scores,
    _observation_key,
    _opposite,
    _METHODS,
)
from origami.evolve.receiver_verify import _check_policy, _check_fresh
from origami.evolve.nexus import _atomic


def text(
    f="A translated the notes.", s="B edited the notes.", q="Who was the translator?"
):
    return f + "\n" + s + "\n" + q + " Reply with just the letter.\nAnswer:"


def experiment(strength=3.0, bias=30.0, nuisance=17.0, generic=4.0):
    # A large label preference and a stronger order response can hide a smaller
    # question-specific relation. The measured sign is for canonical record 0.
    vals = np.zeros((2, 2, 2, 2, 4))
    for a, t, r, z in np.ndindex(2, 2, 2, 2):
        vals[a, t, r, z] = bias * (1 + a + r) + (-1) ** z * (
            generic + (1 - t) * strength + (-1) ** r * nuisance
        )
    return dict(
        gaps=vals.reshape(16, 4).tolist(),
        likelihood=[[-1], [-6], [-3], [-7], [-6], [-5]],
        features=[0, 0, 0, 1],
    )


def policy():
    prompts = []
    answers = []
    records = []
    for i in range(8):
        first = f"A filed the report for project {i}."
        second = f"B verified the report for project {i}."
        for s, t in ((first, second), (second, first)):
            prompts.append(text(s, t, "Who filed the report?"))
            answers.append("A")
            records.append(experiment())
    return _fit_policy("demo", prompts, answers, records)


def test_odd_even_and_null_with_large_nuisances():
    data = experiment()
    c = _coordinates(data["gaps"], 1)
    np.testing.assert_allclose(c["relation"], 3.0)
    np.testing.assert_allclose(c["order"], 0.0)
    assert c["choice_bias"].max() > 30
    np.testing.assert_allclose(_coordinates(data["gaps"], -1)["relation"], -3.0)
    for v in (-8, 0, 4):
        np.testing.assert_allclose(
            _coordinates(experiment(v)["gaps"], 1)["relation"], v
        )
    with pytest.raises(ValueError):
        _coordinates(np.full((16, 4), np.nan), 1)


def test_relabeling_and_reversal_are_not_added_supervision():
    a = _views(text())
    b = _views(text("X translated the notes.", "Y edited the notes."))
    c = _views(text("Y edited the notes.", "X translated the notes."))
    assert len(a["probes"]) == 16 and len(a["reverse"]) == 6
    assert _observation_key(a) == _observation_key(b) == _observation_key(c)
    assert a["orientation"] == b["orientation"] == -c["orientation"]
    v = experiment()
    assert _signals(b, v)[0]["intrinsic"] == -_signals(c, v)[0]["intrinsic"]
    assert _signals(b, v)[0]["intrinsic"] != 0
    assert _signals(b, experiment(0))[0]["intrinsic"] == 0
    v["likelihood"][0] = [-99]
    assert _signals(b, v)[0]["intrinsic"] == 0


def test_positional_blank_and_unsafe_templates_are_not_silently_rewritten():
    p = text(q="Who appears on the second line?")
    assert _restriction(p, _views(p), "records") == "position"
    p = text(q="Who filled in the _ here?")
    assert _restriction(p, _views(p), "records") == "different_task"
    assert _restriction(p, _views(p), "transfer") is None
    for p in (
        text(f="A asked B about it."),
        text(f="A told Alex."),
        text(f="A {item}."),
        text(q="Was it B?"),
        "unstructured",
    ):
        assert _views(p) is None
    p = text("A translated the notes while the editor waited.")
    assert _core(p) == text()
    assert _core(text()) is None


def test_threshold_disagreement_and_no_signal_preserve():
    cfg = policy()
    _validate(cfg, "demo")
    assert set(cfg["settings"]) == set(_METHODS)
    name = "intrinsic"
    t = cfg["settings"][name]["threshold"]
    assert 0 < t < 3
    for a in (0.0, t, -t):
        assert _vote(name, {name: a}, None, cfg)[0] == 0
    for a in (3.0, -3.0):
        assert _vote(name, {name: a}, {name: -a}, cfg) == (0, "clause_conflict")
        assert _vote(name, {name: a}, {name: a}, cfg)[0] == np.sign(a)
    with pytest.raises(ValueError):
        _validate(cfg, "other")
    broken = copy.deepcopy(cfg)
    broken["beta"][0] = float("nan")
    with pytest.raises(ValueError):
        _validate(broken, "demo")
    assert np.isfinite(list(_scores(_views(text()), experiment(), cfg).values())).all()


def test_file_identity_and_equivalent_view_holdout(tmp_path):
    f = tmp_path / "policy.json"
    cfg = policy()
    _atomic(f, cfg)
    assert _check_policy(f, "demo") == cfg
    p = text(
        "Z verified the report for project 0.",
        "Y filed the report for project 0.",
        "Who filed the report?",
    )
    with pytest.raises(ValueError):
        _check_fresh(cfg, p, _views(p))
    _check_fresh(cfg, text(), _views(text()))
    f.write_text(f.read_text().replace("demo", "other"))
    with pytest.raises(ValueError):
        _check_policy(f, "other")


def test_scope_defaults_and_invalid_are_separate():
    import inspect

    sig = inspect.signature(RelationalVerifier.answer)
    assert sig.parameters["apply"].default is False
    assert sig.parameters["restrict_invalid"].default is False
    plan = _views(text())
    assert _opposite(plan, dict(text="A", scores=[-1.0, 1.0])) == "A"
    assert _opposite(plan, dict(text=None, scores=[-1.0, 1.0])) == "B"
    assert _opposite(plan, dict(text=None, scores=[1.0, 1.0])) == "A"
    with pytest.raises(ValueError):
        _fit_policy("demo", [], [], [])


def test_decision_loop_preserves_unsupported_and_rejects_bad_alternative(monkeypatch):
    import sys
    from types import SimpleNamespace
    from origami.evolve import receiver_verify as api

    cfg = policy()
    v = object.__new__(RelationalVerifier)
    v._cfg = cfg
    model = SimpleNamespace(encode=lambda p: [1] * len(p.split()))
    v._reader = SimpleNamespace(
        _runner=SimpleNamespace(
            n=model, _check=lambda: None, generate=lambda p, tokens: ["A"]
        )
    )
    used = []
    p = text(f="A edited the notes.", s="B translated the notes.")
    assert _views(p)["orientation"] == 1
    state = dict(old="B", new="A")

    class Frozen:
        def __init__(self, n, b):
            self.x = np.zeros((1, 40))
            self.work = 7
            self.decode_count = 1

        def branch(self, dose):
            used.append(dose[0])
            return dose[0]

        def finish(self, d):
            return [
                dict(
                    text=state["new" if d else "old"],
                    scores=[-1.0, 2.0],
                    relative=0.1 if d else 0.0,
                )
            ]

    monkeypatch.setitem(
        sys.modules,
        "origami.evolve.correction_mlx",
        SimpleNamespace(Tap=Frozen, batches=lambda n, b: iter([b])),
    )
    monkeypatch.setattr(
        api, "_auxiliary", lambda *args: dict(**experiment(), tokens=100, padded=121)
    )
    out = v.answer(p)
    assert out["reason"] == "contradiction" and out["answer"] == "B" and used == [0]
    out = v.answer(p, apply=True)
    assert out["answer"] == "A" and used[-2:] == [0, 18] and out["continuations"] == 2
    state["new"] = "C"
    out = v.answer(p, apply=True)
    assert (
        out["answer"] == "B"
        and out["reason"] == "decoder_rejected"
        and not out["applied_relative"]
    )
    state["old"] = None
    out = v.answer(p, apply=True)
    assert (
        out["answer"] is None
        and out["reason"] == "malformed_native"
        and not out["probes"]
    )
    out = v.answer(p, restrict_invalid=True)
    assert out["format_repaired"] and out["native"] is None and out["answer"] == "B"
    assert v.answer("not a supported prompt")["reason"] == "unsupported"
    assert v.answer(text(q="Who comes first?"))["probes"] == 0
    with pytest.raises(ValueError):
        v.answer(p, apply=1)
    with pytest.raises(ValueError):
        v.answer(p, scope="automatic")
    with pytest.raises(ValueError):
        v.answer(p, method="unknown")


def test_failed_calibration_does_not_replace_a_policy():
    from types import SimpleNamespace

    cfg = policy()
    v = object.__new__(RelationalVerifier)
    v._cfg = cfg
    v._reader = SimpleNamespace(
        _runner=SimpleNamespace(
            n=SimpleNamespace(encode=lambda s: [1]), _check=lambda: None
        )
    )
    rows = [dict(prompt=text(), answer="A")] * 16
    with pytest.raises(ValueError, match="duplicate"):
        v.calibrate(rows)
    assert v._cfg is cfg
    rows[1] = dict(
        prompt=text("B edited the notes.", "A translated the notes."), answer="B"
    )
    with pytest.raises(ValueError, match="Conflicting"):
        v.calibrate(rows)
    assert v._cfg is cfg
