"""Review thresholds, inference safety, and independent evidence checks."""

from dataclasses import replace
from importlib.resources import files
from copy import deepcopy
import csv
import json
import os

import numpy as np
import pytest

from origami import Evolve, EvolveConfig
from origami.evolve import validate_report, from_source, save_lesson, starter, validate
from origami.evolve.boundary import fit_boundary, lexical
from origami.evolve.evidence import extra_reasons


def report():
    return json.loads(files("origami.workbench").joinpath("alerts.json").read_text())


def test_review_negatives_and_release_budget():
    for settings in [
        dict(selective=True),
        dict(max_false_activation=0.1),
        dict(counterfactual=-1),
        dict(scoped=True, selective=True, max_false_activation=1),
    ]:
        with pytest.raises(ValueError):
            EvolveConfig(**settings)
    pos = np.array([[1.0, 0], [0.99, 0.1]])
    neg = -pos
    cutoff = fit_boundary(pos, neg, np.array([[0.5, 0.1], [-1, 0]]), 0)
    assert min(pos @ cutoff[:-1]) > cutoff[-1] > 0.5 * cutoff[0]
    assert not np.allclose(lexical("old yes now no"), lexical("old no now yes"))
    cfg = EvolveConfig(
        scoped=True, selective=True, max_false_activation=0.1, min_class_recall=0.8
    )
    d = dict(unsupported=dict(n=10, activated=1), classes=[dict(correct=8, n=10)])
    assert not extra_reasons(d, cfg)
    d["unsupported"]["activated"] = 2
    d["classes"][0]["correct"] = 7
    assert len(extra_reasons(d, cfg)) == 2


def test_csv_permissions_and_split_isolation(tmp_path):
    f = tmp_path / "examples.csv"
    with f.open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(["prompt", "answer"])
        writer.writerows((f"device {i}", i % 2) for i in range(64))
    lesson = from_source(f, labels=["left", "right"])
    assert all(r["answer"] in ("left", "right") for r in lesson["lessons"])
    lesson["settings"]["selective"] = True
    with pytest.raises(ValueError):
        validate(lesson)
    lesson["unsupported"] = dict(
        train=["other a"], calibration=["other b"], test=["other c"]
    )
    out = tmp_path / "lesson.json"
    save_lesson(lesson, out)
    if os.name == "posix":
        assert out.stat().st_mode & 0o077 == 0
    lesson["unsupported"]["test"] = ["  Other B "]
    with pytest.raises(ValueError, match="overlapping"):
        validate(lesson)
    lesson = starter()
    lesson["settings"]["counterfactual"] = 0.5
    del lesson["lessons"][0]["pair"]
    with pytest.raises(ValueError):
        validate(lesson)


def test_structural_parity():
    d = report()
    validate_report(d)
    validate_report(
        json.loads(files("origami.workbench").joinpath("evolve.json").read_text())
    )
    for key in ("forced", "routed"):
        broken = deepcopy(d)
        broken.pop(key)
        with pytest.raises(ValueError):
            validate_report(broken)
    for key, value in [
        ("correct", 129),
        ("correct", True),
        ("changed", 0),
        ("both", 100),
        ("lost_pairs", 1),
        ("initial", 1),
    ]:
        broken = deepcopy(d)
        broken["audit"]["target"][key] = value
        with pytest.raises(ValueError):
            validate_report(broken)
    d["settings"].update(selective=True, max_false_activation=0, min_class_recall=0)
    d["classes"] = [dict(n=128, correct=128, on=128)]
    d["boundary"] = dict(
        positive=24, negative=8, calibration=8, calibration_on=0, threshold=0
    )
    d["unsupported"] = dict(n=20, answered=0, activated=0, forced_answers=20)
    validate_report(d)
    d["unsupported"]["activated"] = 1
    with pytest.raises(ValueError):
        validate_report(d)
    d.update(accepted=False, reasons=["unsupported activation budget"])
    validate_report(d)


def test_real_gradient_and_bound_report(tmp_path, monkeypatch):
    from test_evolve import make_model, fixture_training
    from test_generative import rows
    from origami.evolve import load_verified

    path, cfg = make_model(tmp_path)
    cfg = replace(cfg, candidates=0, counterfactual=0.5)
    events = []
    with Evolve(path, config=cfg, device="cpu") as m:
        job = fixture_training(m, monkeypatch)
        job.update(verify=lambda q, a: True, lessons=rows(20), progress=events.append)
        d = m.fit(**job)
        assert d["rounds"][0]["training"]["counterfactual"] > 0
        assert [e["stage"] for e in events] == [
            "practice",
            "training",
            "validation",
        ] * 2
        d = m.audit(dict(target=rows(28), old=rows(32)), records=True)
        assert d["accepted"] and d["classes"]
        fp = m.save_predictions(tmp_path / "predictions.jsonl")
        import hashlib

        assert hashlib.sha256(fp.read_bytes()).hexdigest() == d["predictions_sha256"]
        assert len(fp.read_text().splitlines()) == 8
        assert all("prompt" not in c for c in d["classes"])
        fold = m.export(tmp_path / "branch.safetensors")
        audit = m.save_report(tmp_path / "report.json")
    with load_verified(path, fold, audit, device="cpu") as live:
        assert live.route(["red", "red"]) == [True, True]
        result = live.generate(["red", "red"])
        assert result[0] == result[1]
    d["settings"]["policy"] = "replay"
    audit.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="differs"):
        load_verified(path, fold, audit, device="cpu")


def test_selective_roundtrip_and_abstention(tmp_path):
    from test_evolve import make_model
    from origami.evolve.scope import fit_scope
    torch = pytest.importorskip("torch")

    path, cfg = make_model(tmp_path)
    cfg = replace(cfg, scoped=True, selective=True)
    with Evolve(path, config=cfg, device="cpu") as m:
        ps = m._prompts(["red", "green", "blue"], set())
        m.fold.scope.copy_(torch.tensor(fit_scope(m._features(ps), 2)))
        m._fit_boundary(ps[:1], ps[1:2], ps[2:])
        out = m.fold.export(tmp_path / "x.safetensors")
    with Evolve(path, config=cfg, device="cpu") as m:
        m.mount(out)
        assert m.route(["red", "green", "green"]) == [True, False, False]
        assert m.generate(["green", "green"]) == [None, None]
        assert m.decide(["green"])[0]["action"] == "review"
        assert m.work["decode_positions"] == 0
        assert m.work["scope_positions"] > 0
        assert all(b.gate is None for b in m.fold.blocks.values())


def test_audit_fixtures_agree_with_offline_workbench():
    """The same valid and malformed final reports cross both boundaries."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the JavaScript validator")
    d = report()
    data = [
        d,
        json.loads(files("origami.workbench").joinpath("evolve.json").read_text()),
    ]
    cases = [
        ("audit.target.n", 1),
        ("audit.target.initial", True),
        ("audit.target.gained", 100),
        ("audit.target.both", 100),
        ("forced.target.changed", 0),
        ("routed.target", 129),
        ("settings.max_false_activation", 1),
        ("identifier", "a" * 64),
        ("work.candidates", 0),
        ("work.updates", 2**32),
        ("forced", None),
        ("routed", None),
        ("predictions_sha256", "unbound"),
        ("reasons", ["unknown"]),
    ]
    for path, value in cases:
        child = deepcopy(d)
        dest = child
        *parents, field = path.split(".")
        for part in parents:
            dest = dest[part]
        if value is None:
            dest.pop(field)
        else:
            dest[field] = value
        with pytest.raises(ValueError):
            validate_report(child)
        data.append(child)
    js = files("origami.workbench").joinpath("evolve.js").read_text()
    program = (
        js.split("function openEvolution()")[0]
        + """
    const cases = JSON.parse(require("fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify(cases.map(d=>{
      try{validateEvolution(d);return true;}catch{return false;}
    })));
    """
    )
    actual = json.loads(
        subprocess.check_output(
            [node, "-e", program], input=json.dumps(data).encode(), timeout=15
        )
    )
    assert actual == [True, True] + [False] * len(cases)


def test_cli_selective_lesson(tmp_path):
    from origami.cli import main

    f = tmp_path / "messages.json"
    f.write_text(
        json.dumps(
            [dict(prompt=f"case {i}", answer=str(i % 2), p=i // 2) for i in range(96)]
        )
    )
    outside = tmp_path / "outside.json"
    outside.write_text(
        json.dumps(dict(train=["other a"], calibration=["other b"], test=["other c"]))
    )
    lesson = tmp_path / "lesson.json"
    assert (
        main(
            [
                "evolve",
                "prepare",
                str(f),
                "--pair",
                "p",
                "--counterfactual",
                "0.5",
                "--unsupported",
                str(outside),
                "--max-false-activation",
                "0.1",
                "--min-class-recall",
                "0.7",
                "--out",
                str(lesson),
            ]
        )
        == 0
    )
    d = json.loads(lesson.read_text())
    assert d["settings"]["selective"] and d["settings"]["counterfactual"] == 0.5
    assert (
        d["settings"]["max_false_activation"] == 0.1
        and d["settings"]["min_class_recall"] == 0.7
    )
    assert d["unsupported"] == json.loads(outside.read_text())


def test_review_starter_installed_cli(tmp_path):
    from origami.cli import main
    from origami.evolve import review_lesson

    dest = tmp_path / "paired.json"
    assert (
        main(["evolve", "init", "--review", "--counterfactual", "0.5", str(dest)]) == 0
    )
    assert json.loads(dest.read_text()) == review_lesson(0.5)
    default = review_lesson()
    assert default["settings"]["counterfactual"] == 0
    assert validate(default)["unsupported.test"] == 48


def test_structured_example_checks_before_and_after_inference():
    from pathlib import Path
    from runpy import run_path

    example = (
        Path(__file__).resolve().parents[1] / "examples/generative/review_alert.py"
    )
    propose = run_path(str(example))["propose"]

    class Model:
        calls = 0

        def decide(self, prompts):
            self.calls += 1
            return [{"action": "answer", "answer": "page now"}]

    m = Model()
    for unknown in [
        "DEFERRED",
        "MEDIUM",
        "UNAVAILABLE",
        "NONE",
        "PENDING",
        "UNVERIFIED",
        "SUPPRESSED",
        "DISABLED",
        "low",
        "LOW\nAction:",
    ]:
        assert propose(m, 981, "HIGH", unknown)["action"] == "review"
    assert m.calls == 0
    assert propose(m, 981, "HIGH", "LOW")["action"] == "review"
    assert propose(m, 981, "LOW", "HIGH")["answer"] == "page now"
