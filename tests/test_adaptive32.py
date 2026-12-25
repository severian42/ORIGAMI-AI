"""Offline contract tests for development-only selection and rollback."""

from pathlib import Path
import json
import pytest
import numpy as np
from origami import RSI
from origami.evolve import StrategyEvidence, select_strategy
from origami.evolve.tasks import example_spec


def ev(*patterns, guard=(True, False), confidence=1):
    hits = np.array([list(s) for s in patterns]).reshape(len(patterns), 2, 2) == "1"
    return StrategyEvidence(
        [str(i) for i in range(len(hits))],
        ("a", "b"),
        hits,
        np.where(hits, confidence, -confidence),
        guard,
    )


def test_choice_and_ablation():
    b = ev("1111", "0111", "1001", "0101")
    joint = ev("1111", "1111", "1111", "0000")
    avg = ev("1111", "1111", "1110", "1110")
    broken = ev("1111", "1111", "1111", "1111", guard=(False, True))
    panel = {"avg": avg, "joint": joint, "harm": broken}
    assert select_strategy(b, panel)["choice"] == "joint"
    assert select_strategy(b, panel, rule="mean")["choice"] == "avg"
    assert select_strategy(b, dict(tie=b, harm=broken))["choice"] == "preserve"
    assert select_strategy(joint, {"old": b, "other": avg})["choice"] == "preserve"
    assert select_strategy(b, {"z": avg, "a": avg})["choice"] == "a"
    assert (
        select_strategy(
            b, {"a": joint, "z": ev("1111", "1111", "1111", "0000", confidence=3)}
        )["choice"]
        == "z"
    )
    assert not joint.hits.flags.writeable


def test_invalid_evidence_and_bounded_work(tmp_path):
    b = ev("0000", "1111")
    with pytest.raises(ValueError):
        select_strategy(b, {"bad": ev("1111", "0000", "1111")})
    with pytest.raises(ValueError):
        select_strategy(b, {"preserve": b})
    with pytest.raises(ValueError):
        select_strategy(b, {str(i): b for i in range(33)})
    with pytest.raises(ValueError):
        ev("1111", "0000", confidence=np.nan)
    with pytest.raises(ValueError):
        ev("1111", "0000", guard=(1, 0))
    for kwargs in (
        dict(objectives=["worst", "worst"]),
        dict(rates=[]),
        dict(rates=[0.1]),
        dict(rule="other"),
    ):
        with pytest.raises(ValueError):
            RSI.invariant(**example_spec()).adapt(
                "missing", out=tmp_path / "bad", **kwargs
            )
    assert not (tmp_path / "bad").exists()


def test_tiny_adaptation(tmp_path):
    from test_rsi import tiny_case

    task, model, cfg = tiny_case(tmp_path)
    data = task.lesson()
    data["lessons"] = [
        dict(r, prompt=v + " " + r["prompt"], pair=r["pair"] + "~" + v)
        for r in data["lessons"]
        for v in ("red", "blue")
    ]
    data["settings"].update(
        cfg,
        rehearsal="paired",
        candidates=0,
        format_objective="relational",
        transfer_guard="stopped",
    )
    t = RSI(data, development=task._development, transfer=task._transfer)
    root = tmp_path / "adaptive"
    result = t.adapt(
        model, out=root, objectives=("augment", "relational"), device="cpu"
    )
    assert result["status"] == "preserved" and result["updates"] == 4
    assert not (root / "final").exists() and not list(root.rglob("*.safetensors"))
    assert t.verify_adaptation(root)["choice"] == "preserve"
    with pytest.raises(FileExistsError):
        t.adapt(model, out=root)
    path = root / "selection.json"
    x = json.loads(path.read_bytes())
    x["choice"] = "relational-0"
    path.write_text(json.dumps(x))
    with pytest.raises(ValueError):
        t.verify_adaptation(root)
    with pytest.raises(ValueError, match="Refit differs"):
        t.run(model, out=tmp_path / "wrong", device="cpu", expected_adapter="fake")
    assert not (tmp_path / "wrong" / "report.json").exists()


def test_format_gate_also_catches_an_incorrect_letter_becoming_invalid():
    from origami.evolve.invariant import joint_audit
    from origami.evolve.evidence import extra_reasons
    from origami import EvolveConfig

    rows = []
    for section in ("target", "transfer"):
        for expected in "AB":
            rows.append(
                dict(
                    panel=section,
                    pair="x",
                    layout="alt",
                    expected=expected,
                    original="B",
                    deployed="B",
                    candidate=None if expected == "A" else "B",
                )
            )
    audit = joint_audit(rows, ["alt"], preserve_format=True)
    assert audit["invalidated"] == 1 and not audit["lost"]
    cfg = EvolveConfig(
        candidates=0, rehearsal="paired", format_objective="worst", preserve_format=True
    )
    assert "lost valid answer format" in extra_reasons(dict(format_audit=audit), cfg)
    with pytest.raises(ValueError):
        EvolveConfig(preserve_format=True)


def test_only_selected_trial_gets_a_final_audit(tmp_path, monkeypatch):
    # A controlled interface test. The tiny model test exercises real training.
    task = RSI.invariant(**example_spec())
    calls = []

    def fake(model, *, out, settings, development_only=False, **kwargs):
        calls.append((out.name, development_only))
        out.mkdir()
        identity = dict(model="m", steps=3)
        if development_only:

            def rows(yes):
                return {
                    "hits": [[[yes] * 2] * 2] * 2,
                    "margins": [[[1 if yes else -1] * 2] * 2] * 2,
                    "protected": [True],
                }

            doc = dict(
                task_sha256=task._fingerprint(),
                adaptive_settings=settings,
                identity=identity,
                strategy=dict(
                    views=["one", "two"],
                    identifier=out.name,
                    before=rows(False),
                    after=rows(out.name == "worst-0"),
                ),
                work={"updates": 3},
                status="developed",
            )
        else:
            assert (
                kwargs["expected_model"] == "m"
                and kwargs["expected_adapter"] == "worst-0"
            )
            doc = dict(identity=identity, status="blocked", work={"updates": 3})
            (out / "report.json").write_text(
                json.dumps(dict(rounds=[dict(identifier="worst-0")], settings=settings))
            )
        (out / "decision.json").write_text(json.dumps(doc))
        return doc

    monkeypatch.setattr(task, "run", fake)
    monkeypatch.setattr(task, "verify_run", lambda d: dict(status="blocked"))
    root = tmp_path / "run"
    result = task.adapt("mock", out=root, objectives=("augment", "worst"))
    assert calls == [("augment-0", True), ("worst-0", True), ("final", False)]
    assert result["choice"] == "worst-0" and not result["accepted"]
    assert task.verify_adaptation(root)["updates"] == 9
