"""CPU-only invariants for the scoped NEXUS correction policy."""

import json
import numpy as np
import pytest

from origami import ReceiverCorrector, order_event
from origami.evolve.correction import (
    CorrectionPolicy,
    _solve,
    _kernel,
    _request,
    _choose,
    _METHODS,
    _validate_events,
    _SUFFIX,
    digest,
    parse_record,
    tangent_step,
)


def tables(names="BCDE"):
    return [
        order_event(
            "case" + names[i],
            (names[i], names[i + 1]),
            ("{name} signed the invoice.", "{name} inspected the invoice."),
            ("Who signed it?", "Who inspected it?"),
            suffix=_SUFFIX + "\nAnswer:",
        )
        for i in (0, 2)
    ]


def synthetic(names="BCDE", bad=False):
    ev = tables(names)
    prompts, y = _validate_events(ev)
    rows = [r for e in ev for k in ("role", "order") for r in e[k]]
    x = np.zeros((len(y), 40))
    x[:, 0] = x[:, -1] = y
    arms = {}
    for v in (0, 9, -9, 18, -18):
        answers = []
        for p, target in zip(prompts, y):
            pair = parse_record(p)[0]
            t = target if bad or len(answers) % 3 == 1 else -target
            if v:
                t = np.sign(v)
            answers.append(dict(text=pair[int(t < 0)]))
        arms[str(v)] = answers
    return dict(x=x.tolist(), rows=rows, state="test", arms=arms, y=y.tolist())


def test_two_record_input_and_narrow_scope():
    p = tables()[0]["role"][0]["prompt"]
    assert parse_record(p)[0] == ("B", "C")
    for x in (
        p.replace("B signed", "C signed"),
        p.replace("C inspected", "C and F inspected"),
        p.replace(_SUFFIX, ""),
        "Who is first?",
        p + "\nAnswer:",
    ):
        assert parse_record(x) is None
    with pytest.raises(ValueError):
        parse_record("")
    e = tables()
    e[0]["role"][4]["prompt"] = e[0]["role"][0]["prompt"]
    with pytest.raises(ValueError):
        _validate_events(e)


def test_tangent_and_step_bound():
    g = np.random.default_rng(28)
    h, v = g.normal(size=(2, 9, 96))
    gap = np.linspace(-0.5, 0.5, len(h))
    dx = tangent_step(h, v, gap)

    def lens(a):
        return (a * v).sum(1) / np.sqrt((a * a).mean(1))

    np.testing.assert_allclose((h * dx).sum(1), 0, atol=1e-6)
    np.testing.assert_allclose(
        (lens(h + 1e-4 * dx) - lens(h - 1e-4 * dx)) / 2e-4, gap, atol=1e-6
    )
    big = tangent_step(h, v, np.full(len(h), 18.0))
    assert np.max(np.linalg.norm(big, axis=1) / np.linalg.norm(h, axis=1)) <= 0.120001
    np.testing.assert_allclose(tangent_step(h, v, np.zeros(9)), 0)
    np.testing.assert_allclose(tangent_step(h, v * 0, gap), 0)
    with pytest.raises(ValueError):
        tangent_step(h, np.full_like(h, np.inf), gap)
    with pytest.raises(ValueError):
        tangent_step(h, v, np.ones(9) * 33)


def test_ridge_solution_matches_weighted_first_order_condition():
    rng = np.random.default_rng(33)
    K = _kernel(rng.normal(size=(16, 4)), np.zeros((1, 4)))
    assert K.shape == (16, 1)
    x = rng.normal(size=(16, 4))
    K = _kernel(x, x)
    y = np.tile([1, -1, 1, -1, -1, 1, -1, 1], 2)
    weights = rng.uniform(0.5, 5, size=16)
    a = _solve(K, y, weights, True)
    G = np.diag(weights) + 3 * np.kron(
        np.eye(2), np.eye(8) - np.outer(y[:8], y[:8]) / 8
    )
    np.testing.assert_allclose(G @ (K @ a - y) + 0.35 * a, 0, atol=1e-11)
    assert not np.allclose(_solve(K, y, weights, "shuffle"), a)


def test_select_preserve_and_implement_clean_positive_control():
    pol, log = CorrectionPolicy.calibrate(synthetic(), synthetic("FGHJ"))
    assert set(pol.settings) == set(_METHODS)
    assert log["paired"]["pick"][2] > 0
    assert log["paired"]["pick"][3] == 0
    x = np.array(synthetic()["x"])
    score = pol.signals(x)["paired"]
    assert np.all(np.sign(score) == np.asarray(synthetic()["y"]))
    assert pol.signals(x[:1])["paired"][0] == pytest.approx(score[0])
    p, r = CorrectionPolicy.calibrate(synthetic(), synthetic("FGHJ", bad=True))
    assert r["paired"]["pick"][2:] == [0, 0, 0]
    assert not p.prescribe(x)[0].any()
    with pytest.raises(ValueError):
        CorrectionPolicy.calibrate(synthetic(), synthetic())


def test_cannot_override_valid_with_validity_rule():
    policy, _ = CorrectionPolicy.calibrate(synthetic(), synthetic("FGHJ"))
    values = {m: 2.0 for m in _METHODS}
    policy.settings["validity"] = [9, 0.5]
    for answer in ("C", "B"):
        assert (
            _request("validity", ("B", "C"), values, policy, dict(text=answer))[0] == 0
        )
    req = _request("validity", ("B", "C"), values, policy, dict(text="wrong"))
    assert req[0] == 9
    assert _choose("validity", req, dict(text="wrong"), dict(text="C"))[1] == "reject"
    assert (
        _choose("validity", req, dict(text="wrong"), dict(text="B"))[1] == "intervene"
    )
    with pytest.raises(ValueError):
        _request("guarded", ("B", "C"), values, policy)


def test_policy_binding_and_corruption(tmp_path):
    pol, _ = CorrectionPolicy.calibrate(synthetic(), synthetic("FGHJ"))
    file = tmp_path / "frozen.json"
    pol.save(file)
    clone = CorrectionPolicy.load(file)
    assert digest(clone._record) == digest(pol._record)
    with pytest.raises(FileExistsError):
        pol.save(file)
    c = object.__new__(ReceiverCorrector)
    c._runner = type("R", (), {"_check": lambda self: None})()
    c._policy = clone
    c._stamp = "different"
    with pytest.raises(ValueError, match="receiver"):
        c._check()
    c._stamp = "test"
    c._check()
    raw = json.loads(file.read_text())
    raw["settings"]["paired"][0] = 30
    file.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        CorrectionPolicy.load(file)


def test_guarded_and_single_pass_decide_from_different_observations():
    pol, _ = CorrectionPolicy.calibrate(synthetic(), synthetic("FGHJ"))
    pair = "X", "Y"
    pol.settings.update(paired=[9, 0.3], checked=[18, 0.6], validity=[9, 0.0])
    values = {m: -0.45 for m in _METHODS}
    original = dict(text="X")
    assert _request("paired", pair, values, pol)[0] == -9
    with pytest.raises(ValueError):
        _request("guarded", pair, values, pol)
    assert _request("guarded", pair, values, pol, original)[0] == 0
    assert _request("guarded", pair, values, pol, dict(text=None))[0] == -9
    values["checked"] = -0.9
    req = _request("guarded", pair, values, pol, original)
    assert req == (-18, -0.9, "Y")
    for proposal in ("", None, "X", "Y.", "Z"):
        assert _choose("guarded", req, original, dict(text=proposal)) == (
            original,
            "reject",
        )
    assert _choose("guarded", req, original, dict(text="Y"))[1] == "intervene"
    assert _request("guarded", pair, values, pol, dict(text="Y"))[0] == 0


def test_invalid_labels_and_corrupt_settings_are_refused(tmp_path):
    t = tables()
    for r in t[0]["order"] + t[0]["role"]:
        r["prompt"] = r["prompt"].replace("B ", "B C ")
    with pytest.raises(ValueError):
        _validate_events(t)
    pol, _ = CorrectionPolicy.calibrate(synthetic(), synthetic("FGHJ"))
    from origami.evolve.nexus import _atomic

    for i, settings in enumerate(
        ({"fake": [9, 0.0]}, {"paired": [30, 0.0]}, {"paired": [9, -0.5]})
    ):
        path = tmp_path / str(i)
        _atomic(path, dict(pol._record, settings=settings))
        with pytest.raises(ValueError):
            CorrectionPolicy.load(path)
    with pytest.raises(ValueError):
        pol.signals(np.zeros((1, 41)))
    with pytest.raises(ValueError):
        pol.signals(np.full((1, 40), np.nan))


def test_untrained_fallback_only_changes_invalid_exact_codes():
    from origami.evolve.correction import _repair_invalid

    for pair in (("B", "D"), ("D", "B")):
        for scores in ((23.0, 21.0), (0.0, 0.0), (-4.0, 0.0)):
            for code in pair:
                assert _repair_invalid(pair, dict(text=code, scores=scores)) == (
                    code,
                    "preserve",
                )
            for invalid in (None, "C", "", pair[1] + "."):
                assert _repair_invalid(pair, dict(text=invalid, scores=scores)) == (
                    pair[int(scores[0] < scores[1])],
                    "restrict",
                )
    with pytest.raises(ValueError):
        _repair_invalid(pair, dict(text=None, scores=(np.nan, 0)))
