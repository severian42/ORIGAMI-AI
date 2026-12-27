"""CPU regressions. No private datasets or pretrained weights."""

import copy
import numpy as np
import pytest
from origami import AdaptiveVerifier
from origami.evolve import adaptive_verify as a
from origami.evolve.nexus import _atomic, digest


def item(i, *, swap=False, pair="AB"):
    lines = [f"{pair[0]} filed the plan {i}.", f"{pair[1]} drafted the plan {i}."]
    if swap:
        lines.reverse()
    return dict(
        prompt="\n".join(
            lines + ["Who filed the plan? Reply with just the letter.", "Answer:"]
        ),
        group=str(i),
        answer=pair[0],
    )


def case(y, correct):
    # The generative and activation readouts both separate the classes,
    # whereas lexical similarity is misleading.
    v = np.array([0.88] * 7 + [-0.03] * 3) * y
    return dict(v=v, base=y if correct else -y, c=np.zeros(8), d=np.zeros(8))


def examples():
    return [
        (case((-1) ** i, i % 3 != 0), (-1) ** i, str(i), "fit" if i < 60 else "guard")
        for i in range(84)
    ]


def fit(rows=None):
    return a._fit(
        examples() if rows is None else rows, "frozen", {digest(i) for i in range(84)}
    )


def test_fit_selects_and_preserves():
    cfg = fit()
    assert cfg["guard_support"] == 8
    for y in (-1, 1):
        assert a._predict(cfg, case(y, False))["sign"] == y
        assert a._predict(cfg, case(y, True))["sign"] == 0
    r = case(1, False)
    r["base"] = 0
    assert a._predict(cfg, r)["reason"] == "malformed_native"


def test_counterfactual_alignment_and_nonfinite():
    p = item(0)["prompt"]
    v = np.zeros((2, 2, 2, 2, 4))
    v[:, 0, :, 0, :] = 4
    v[:, 0, :, 1, :] = -4
    r = dict(
        native=dict(text="B", scores=[-1, 3]),
        features=[0] * 40,
        gaps=v.reshape(16, 4),
        likelihood=[[-1], [-5], [-1], [-5], [-1], [-1]],
    )
    z = a._sample(p, r)
    assert abs(z["v"][1]) > 0.9
    assert z["base"] == -1
    r["native"]["scores"].reverse()
    w = a._sample(item(0, swap=True)["prompt"], r)
    np.testing.assert_allclose(z["v"], -w["v"])
    np.testing.assert_allclose(a._design(z), a._design(w))
    r["features"][0] = float("nan")
    with pytest.raises(ValueError):
        a._sample(p, r)


def test_group_reweighting():
    rows = examples()
    np.testing.assert_allclose(fit()["beta"], fit(rows + rows[:10])["beta"], atol=1e-11)


def test_overlap_detection():
    f = [item(i) for i in range(18)]
    g = [item(i) for i in range(18, 33)]
    _, views = a._prepare(f, g)
    alt = item(0, swap=True, pair="XY")
    with pytest.raises(ValueError, match="overlap"):
        a._new(dict(views=views), alt["prompt"])
    with pytest.raises(ValueError, match="crosses"):
        a._prepare(f, g + [alt])
    with pytest.raises(ValueError, match="Conflicting"):
        a._prepare(f, g + [dict(alt, group="hidden")])
    with pytest.raises(ValueError, match="Conflicting"):
        a._prepare(f + [dict(alt, answer="Y")], g)
    shortened = item(1)["prompt"].replace("plan 1.", "plan 1 while we waited.")
    with pytest.raises(ValueError, match="overlap"):
        a._new(dict(views=views), shortened)


def test_zero_support_ties_and_contradiction():
    cfg = fit()
    assert a._cutoff([(0.91, False, "a"), (0.92, True, "b"), (0.92, True, "c")])[0] == 1
    assert a._cutoff([(0.93, True, "a"), (0.97, True, "a")])[0] == 1
    x = case(1, False)
    cfg["threshold"] = a._predict(cfg, x)["score"]
    assert a._predict(cfg, x)["sign"] == 0
    x["v"][4:] = 0
    assert a._predict(cfg, x)["reason"] == "single_source"


def test_binding_and_provenance(tmp_path):
    p = tmp_path / "selected.json"
    cfg = fit()
    _atomic(p, cfg)
    assert a._load_route(p, "frozen") == cfg
    with pytest.raises(ValueError):
        a._load_route(p, "other")
    for key, value in [
        ("threshold", 0.1),
        ("beta", [[1]]),
        ("views", []),
        ("guard_support", 0),
        ("channels", []),
    ]:
        with pytest.raises(ValueError):
            a._validate(dict(cfg, **{key: value}), "frozen")
    p.write_bytes(p.read_bytes().replace(b"frozen", b"edited"))
    with pytest.raises(ValueError, match="Changed"):
        a._load_route(p, "edited")


def test_no_supported_repair_no_authority():
    rows = [
        (case(y, True) if s == "guard" else t, y, g, s) for t, y, g, s in examples()
    ]
    cfg = fit(rows)
    assert cfg["threshold"] == 1 and not a._predict(cfg, case(1, False))["sign"]
    with pytest.raises(ValueError, match="correct guard"):
        fit([(case(y, False), y, g, s) for t, y, g, s in examples()])


def test_shortening_requires_alignment_from_both_measurements():
    p = item(0)["prompt"].replace("plan 0.", "plan 0 while the clerk waited.")
    original = dict(
        native=dict(text="B", scores=[1.0, 2.0]),
        gaps=np.zeros((16, 4)),
        likelihood=[[-1], [-5], [-1], [-6], [-1], [-1]],
        features=[0.5, 0.2, 0, 0] + [0.2] * 36,
    )
    shorter = copy.deepcopy(original)
    shorter["features"] = [-0.5, 0.2, 0, 0]
    z = a._sample(p, dict(**original, short=shorter))
    assert z["v"][7] == 0 and z["v"][9] == 0 and z["v"][8] > 0


def test_unsupported_prompt_preserved_and_close(monkeypatch):
    from types import SimpleNamespace

    closed = []
    reader = SimpleNamespace(
        _runner=SimpleNamespace(
            n=SimpleNamespace(encode=lambda s: [1]),
            generate=lambda p, tokens: ["ordinary"],
            _check=lambda: None,
        ),
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(a, "ReceiverCorrector", lambda *args, **kw: reader)
    with AdaptiveVerifier("fixture") as verifier:
        with pytest.raises(ValueError, match="Calibrate"):
            verifier.answer("hello")
        verifier._cfg = fit()
        with pytest.raises(ValueError):
            verifier.answer("hello", apply=1)
        res = verifier.answer("hello", apply=True)
        assert (
            res["answer"] == "ordinary"
            and not res["probes"]
            and res["reason"] == "unsupported"
        )
    assert len(closed) == 1 and verifier._cfg is None


@pytest.mark.parametrize(
    "reply,do_apply,expected,reason",
    [
        ("A", True, "A", "confirmed_decode"),
        ("B", True, "B", "decoder_rejected"),
        (None, True, "B", "decoder_rejected"),
        ("A", False, "B", "review"),
    ],
)
def test_live_proposal_must_decode(monkeypatch, reply, do_apply, expected, reason):
    from types import SimpleNamespace
    import sys

    reader = SimpleNamespace(
        _runner=SimpleNamespace(
            n=SimpleNamespace(encode=lambda s: [1]), _check=lambda: None
        ),
        close=lambda: None,
    )
    monkeypatch.setattr(a, "ReceiverCorrector", lambda *args, **kw: reader)
    steps = []

    class FakeTap:
        work = 1
        decode_count = 1

        def __init__(self, *args):
            pass

        def branch(self, dose):
            steps.append(dose[0])
            return dose[0]

        def finish(self, cmd):
            return [
                dict(text="B" if cmd == 0 else reply, relative=0 if not cmd else 0.05)
            ]

    mod = SimpleNamespace(Tap=FakeTap, batches=lambda n, p: iter([[1]]))
    monkeypatch.setitem(sys.modules, "origami.evolve.correction_mlx", mod)
    monkeypatch.setattr(
        a, "_measure", lambda *args: dict(tokens=10, padded=12, short=None)
    )
    monkeypatch.setattr(a, "_trace", lambda *args: {})
    monkeypatch.setattr(a, "_sample", lambda *args: case(1, False))
    with AdaptiveVerifier("fixture") as verifier:
        verifier._cfg = fit()
        out = verifier.answer(item(512)["prompt"], apply=do_apply)
    assert out["native"] == "B" and out["proposed"] == "A"
    assert out["answer"] == expected and out["reason"] == reason
    assert steps == ([0, 18] if do_apply else [0])
    assert bool(out["applied_relative"]) == (expected == "A")


def test_fallback_keeps_valid_native_and_discloses_ties():
    p = dict(pair=("B", "A"))
    for old, expected in (("B", "B"), ("B.", "A"), (None, "A")):
        r = dict(text=old, scores=[0.5, 1.0])
        assert a._formatted(p, r)["text"] == expected and r["text"] == old
    assert a._formatted(p, dict(text=None, scores=[2.0, 2.0]))["text"] == "B"
    with pytest.raises(ValueError):
        a._formatted(p, dict(text=None, scores=[np.nan, 2.0]))


def test_binding_of_fallback_mode(monkeypatch, tmp_path):
    from types import SimpleNamespace

    reader = SimpleNamespace(_stamp="frozen", close=lambda: None)
    monkeypatch.setattr(a, "ReceiverCorrector", lambda *args, **kw: reader)
    p = tmp_path / "choice.json"
    _atomic(p, dict(fit(), restrict_invalid=True))
    with pytest.raises(ValueError, match="restrict_invalid"):
        AdaptiveVerifier("fixture", policy=p)
    v = AdaptiveVerifier("fixture", policy=p, restrict_invalid=True)
    v.close()
    with pytest.raises(ValueError):
        AdaptiveVerifier("fixture", restrict_invalid="yes")
