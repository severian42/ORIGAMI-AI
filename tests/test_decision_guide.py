"""Independent correction tests. The base path requires NumPy only."""

from dataclasses import replace
from types import SimpleNamespace
import copy

import numpy as np
import pytest

from origami import DecisionGuide, Evolve, EvolveConfig
from origami.evolve import validate_report


class Tokens:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


class Reader:
    config = EvolveConfig(candidates=0, rehearsal="paired")
    cfg = SimpleNamespace(tokens=3, stop="eos", max_length=16)
    tok = Tokens()

    def __init__(self):
        self.reads = []

    def _score(self, rows):
        self.reads.extend(rows)
        # First prompt prefers A, second prefers B for each pair.
        return np.array([0.1, 3.0, 3.0, 0.1] * (len(rows) // 4)), []


def test_priority_and_validation():
    prior = {"x": 0.9}
    guide = DecisionGuide(lambda k: "A", 1, prior)
    prior["x"] = 0.0
    assert guide.priority("x", 0.98, 0.2) == pytest.approx(0.1)
    assert guide.priority("x", 0.4, 0.8) == pytest.approx(0.9)
    assert guide.priority("x", 0.9, 0.9) == pytest.approx(0.5)
    assert DecisionGuide(str, 1, strategy="uncertainty").priority("x", 0.5, 0.5) == 1
    assert DecisionGuide(str, 1, strategy="inconsistency").priority("x", 0.1, 0.9) == 0
    with pytest.raises(TypeError):
        guide.scores["x"] = 0.0
    for v in [True, -1, 1.1, float("nan"), float("inf"), "bad"]:
        with pytest.raises(ValueError):
            DecisionGuide(str, 1, {"x": v})
    for arg in [
        dict(budget=0),
        dict(budget=True),
        dict(review=None),
        dict(scores=None),
        dict(choices=("A", "A")),
        dict(strategy="unknown"),
        dict(strategy="random"),
    ]:
        with pytest.raises(ValueError):
            replace(guide, **arg)
    with pytest.raises(ValueError):
        guide._start(Reader(), ["y", "y"], "")
    with pytest.raises(ValueError):
        guide._start(Reader(), ["x"], "")
    with pytest.raises(ValueError):
        replace(guide, choices=("AA", "B"))._start(Reader(), ["x", "x"], "")
    with pytest.raises(ValueError):
        guide._start(Reader(), ["x", "x"], "bad")


def test_budgeted_admission_and_redraw():
    calls = []

    def review(k):
        calls.append(k)
        return "B" if k == "high" else None

    g = DecisionGuide(review, 1, {"low": 0.9, "high": 0.05})
    m = Reader()
    case = g._start(m, ["low", "high", "low", "high"], "")
    qs = ["x", "y", "z", "w"]
    probes = [([ord(q)], [], None, None) for q in qs]
    bank = {}

    def collect():
        return case.collect(
            m, qs, probes, lambda q, a: {"y": "B", "w": "A"}[q] == a, bank
        )

    first = collect()
    assert first["wrong_choices"] == 2 and first["corrected_pairs"] == 1
    assert calls == ["high"]
    assert [bank[i][0][2] for i in (1, 3)] == ["B", "A"]
    assert collect()["deferred"] == 1 and calls == ["high", "low"]
    assert collect()["reviewed"] == 0 and len(bank) == 2 and len(m.reads) == 12


@pytest.mark.parametrize("label,verdict", [("C", True), ("A", False), ("B", 1)])
def test_fail_closed(label, verdict):
    engine = Reader()
    session = DecisionGuide(lambda k: label, 1, {"x": 0.3})._start(
        engine, ["x", "x"], ""
    )
    archive = {}
    with pytest.raises(ValueError):
        session.collect(
            engine,
            ["x", "y"],
            [([120],), ([121],)],
            lambda q, a: True if q == "x" else verdict,
            archive,
        )
    assert not archive


def test_real_torch_rehearsal_and_report_rejection(tmp_path, monkeypatch):
    from test_evolve import make_model, fixture_training
    from test_generative import rows

    path, cfg = make_model(tmp_path)
    cfg = replace(cfg, candidates=0, rehearsal="paired", batch=4)
    with Evolve(path, config=cfg, device="cpu") as m:
        args = fixture_training(m, monkeypatch)
        args.update(
            lessons=rows(36),
            verify=lambda q, x: x == {"25": "blue", "26": "red"}.get(q, x),
            discovery_pairs=["p", "p"],
            guide=DecisionGuide(
                lambda k: "blue", 1, {"p": 0.99}, choices=("red", "blue")
            ),
        )
        fit = m.fit(**args)
        assert fit["rounds"][0]["review"]["confirmed"] == 1
        assert fit["rounds"][0]["training"]["rehearsal"]["archive_rows"] == 2
        assert fit["rounds"][1]["review"]["scored"] == 0
        report = m.audit(dict(target=rows(28), old=rows(32)))
        validate_report(report)
        for key in [
            "deferred",
            "reviewed",
            "confirmed",
            "wrong_choices",
            "corrected_pairs",
            "scored",
        ]:
            changed = copy.deepcopy(report)
            changed["rounds"][0]["review"][key] = 99
            with pytest.raises(ValueError):
                validate_report(changed)
        changed = copy.deepcopy(report)
        del changed["guidance"]
        with pytest.raises(ValueError):
            validate_report(changed)


def test_reviewer_exception_after_training_restores_original(tmp_path, monkeypatch):
    from test_evolve import make_model, fixture_training
    from test_generative import rows

    path, cfg = make_model(tmp_path)
    cfg = replace(cfg, candidates=0, rehearsal="paired", batch=4)
    with Evolve(path, config=cfg, device="cpu") as m:
        calls = []

        def review(k):
            if calls:
                raise LookupError("review unavailable")
            calls.append(k)
            return "red"

        args = fixture_training(m, monkeypatch)
        args.update(
            questions=["24", "25", "26", "27"],
            lessons=rows(36),
            verify=lambda q, x: True,
            discovery_pairs=["p", "p", "q", "q"],
            guide=DecisionGuide(
                review, 1, {"p": 0.3, "q": 0.6}, choices=("red", "blue")
            ),
        )
        initial = m.fold.identifier()
        with pytest.raises(LookupError):
            m.fit(**args)
        assert m.fold.identifier() == initial
        with pytest.raises(RuntimeError):
            m.export(tmp_path / "failed.safetensors")


def test_no_secret_scores_in_logs():
    g = DecisionGuide(lambda key: "A", 1, {"my-private-key": 0.4})
    assert "my-private-key" not in repr(g)


def test_example_splits_and_truth():
    from pathlib import Path
    import runpy

    module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/v22/guided.py")
    )
    records = list(module["fixture"]())
    for model in ["smol", "lfm"]:
        job, tests, states, labels, answers = module["make_lesson"](records, model)
        assert len(states) == 16 and states.keys() == labels.keys()
        assert all(
            r["prompt"] not in answers
            for r in tests["target"] + job["validation"]["target"]
        )
        for i in range(0, len(job["questions"]), 2):
            k = job["discovery_pairs"][i]
            a, b = job["questions"][i : i + 2]
            assert answers[a] == labels[k] and answers[b] != labels[k]
        with pytest.raises(ValueError):
            module["make_lesson"](
                records + [dict(records[0], id="again", split="test")], model
            )


def test_preflight_never_calls_the_reviewer(tmp_path):
    from test_evolve import make_model
    from test_generative import rows

    path, cfg = make_model(tmp_path)
    cfg = replace(cfg, candidates=0, rehearsal="paired", batch=4)

    def review(_):
        pytest.fail("preflight must not consume a review")

    with Evolve(path, config=cfg, device="cpu") as m:
        args = dict(
            questions=["24", "25"],
            anchors=rows(0) + rows(4) + rows(8),
            lessons=rows(12),
            calibration=rows(16) + rows(20) + rows(26),
            discovery_pairs=["a", "a"],
            validation=dict(target=rows(30), old=rows(34)),
            tests=dict(target=rows(38), old=rows(42)),
        )
        m.preflight(
            **args, guide=DecisionGuide(review, 1, {"a": 0.5}, choices=("red", "blue"))
        )
        with pytest.raises(ValueError, match="match exactly"):
            m.preflight(
                **args,
                guide=DecisionGuide(review, 1, {"b": 0.5}, choices=("red", "blue")),
            )
        with pytest.raises(ValueError, match="overlapping"):
            m.preflight(
                **dict(args, tests=args["validation"]),
                guide=DecisionGuide(review, 1, {"a": 0.5}, choices=("red", "blue")),
            )
