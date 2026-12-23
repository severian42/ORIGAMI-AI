"""Unified local RSI. Keep the contract and arithmetic tests model-free."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from origami import DecisionGuide, Evolve, EvolveConfig, LearningPlan, RSI
from origami.evolve import validate_report
from origami.evolve.layouts import summarize
from origami.evolve.rsi import _actions, _ledger
from origami.evolve.tasks import example_spec


def test_json_round_trip_and_blind_renderer(tmp_path):
    from origami.cli import main

    p = tmp_path / "task.json"
    assert main(["rsi", "init", str(p)]) == 0
    assert main(["rsi", "inspect", str(p)]) == 0
    with pytest.raises(SystemExit):
        main(["rsi", "init", str(p)])
    task = RSI.from_json(p)
    assert task.lesson() == RSI.example().lesson()
    snapshot = task.lesson()
    snapshot["lessons"].clear()
    assert len(task.lesson()["lessons"]) == 8
    calls = []

    def render(text, instruction, choices, form):
        calls.append((form, choices))
        return f"{form} {text} {choices}"

    x = RSI.binary(**example_spec(), render=render, layouts=("a", "b"))
    a, b = x.lesson()["discover"][:2]
    assert a["pair"] == b["pair"] and [a["answer"], b["answer"]] == ["A", "B"]
    assert calls[:2] == [("a", ("Deliver", "Retry")), ("a", ("Retry", "Deliver"))]
    assert len(calls) == 2 * (32 + 4 + 6)


def test_keep_groups_and_contexts_together(tmp_path):
    for edits in [
        dict(id="job1"),
        dict(answer="A"),
        dict(split="tune"),
        dict(group="job1"),
        dict(text=example_spec()["records"][0]["text"].upper()),
    ]:
        spec = example_spec()
        spec["records"][-1].update(edits)
        with pytest.raises(ValueError):
            RSI.binary(**spec)
    t = RSI.example()
    for kwargs in [
        dict(mode="fake"),
        dict(mode="search", preview=True),
        dict(d1="file"),
        dict(mode="supervised", review=lambda i: "A"),
        dict(records=1),
    ]:
        with pytest.raises(ValueError):
            t.run("absent", out=tmp_path / "new", **kwargs)
    with pytest.raises(FileExistsError):
        t.run("absent", out=tmp_path)


def test_whole_event_is_the_unit_and_actions_reverse():
    rows = [
        dict(panel="target", pair=str(i // 2), expected=y, original=o, deployed=d)
        for i, (y, o, d) in enumerate(zip("ABBAAB", "ABAAAB", "ABBAAA"))
    ]
    stats = _ledger(rows, {"0": "fire", "1": "fire", "2": "copy"})
    assert stats == dict(total=2, initial=1, correct=1, gained=1, lost=1)
    a = _actions(rows, ["take", "pass"])
    assert a["take"]["lost"] == 1 and a["pass"]["gained"] == 1
    assert a["take"]["total"] == 4


def test_reference_sensitivity():
    from origami.evolve.predictive import POLICIES

    def decision(effects):
        return LearningPlan(
            (),
            3,
            0.0,
            ((),) * len(POLICIES),
            (),
            (),
            (effects,) * len(POLICIES),
            "a",
            None,
            1,
        ).stability()

    assert decision([1, 2, 4])["minimum_without_one"] == pytest.approx(1.5)
    assert decision([1, 2, 4])["supported"]
    assert not decision([0, 0, 4])["supported"]
    assert not decision([-1, 5, 6])["supported"]


def test_malformed_priority_when_conditional_student_is_perfect():
    from test_decision_guide import Reader

    visited = []
    g = DecisionGuide(lambda key: visited.append(key) or "A", 1, strategy="output")
    m = Reader()

    def decode(rows, paths):
        answers = {
            ord("x"): ("A", 65),
            ord("y"): ("B", 66),
            ord("z"): (None, 65),
            ord("w"): ("V", 86),
        }
        values = [answers[r[0][0]] for r in rows]
        paths.extend([[v, 0] for _, v in values])
        return [a for a, _ in values]

    m._decode = decode
    case = g._start(m, ["good", "good", "bad", "bad"], "")
    qs = ["x", "y", "z", "w"]
    r = case.collect(
        m, qs, [([ord(q)], [], None, None) for q in qs], lambda q, a: True, {}
    )
    assert visited == ["bad"]
    assert r["wrong_choices"] == 0 and r["wrong_first"] == 1 and r["wrong_stopped"] == 2
    assert r["decoded"] == 4 and r["malformed"] == 2


def test_sparse_transitions_and_malformed_histograms():
    stats, cond, miss = summarize({"111111111110": 1, "111100111010": 1}, 2, True)
    assert cond["lost"] == 0 and miss == [0, 1]
    assert stats["first"]["lost"] == 1 and stats["stopped"]["lost"] == 1
    for hist in [
        {"101": 2},
        {"1" * 12: True},
        {"1" * 12: 3},
        {"1" * 12: 1},
        {"x" * 12: 2},
    ]:
        with pytest.raises(ValueError):
            summarize(hist, 2, True)


@pytest.mark.parametrize("guard", ["margin", "first", "stopped"])
def test_isolate_exact_guards_churn_and_sealed_refusal(tmp_path, monkeypatch, guard):
    from test_evolve import make_model, fixture_training
    from test_generative import rows
    from test_predictive_learning import panel
    from origami.evolve import predictive

    path, cfg = make_model(tmp_path)
    protected = {"format": panel(40)}
    tests = dict(target=rows(28), old=rows(32))
    with Evolve(
        path, config=replace(cfg, transfer_guard=guard, max_ppl=100000), device="cpu"
    ) as e:
        args = fixture_training(e, monkeypatch)
        e.fit(**args)
        calls = []

        def measured(engine, data):
            ids = np.array([r[1][0] for r in data]).reshape(-1, 2)
            if calls and guard != "stopped":
                ids[0, 0] = 99
            calls.append(1)
            return np.ones((2, 2)), ids

        monkeypatch.setattr(predictive, "_margins", measured)
        decoded = []

        def decode(data, *, paths=None):
            if paths is not None:
                paths.extend([r[1] for r in data])
            if paths is not None:
                paths.batch(range(len(data)), 2, "float32")
            y = [r[2] for r in data]
            if decoded:
                y[0] = None
            decoded.append(1)
            return y

        monkeypatch.setattr(e, "_decode", decode)
        if guard != "margin":
            with pytest.raises(ValueError, match="requires transfer"):
                e.audit(tests)
        r = e.audit(tests, transfer=protected, records=True)
        validate_report(r)
        f = r["transfer"]["format"]
        assert f["lost"] == 0 and r["accepted"] == (guard == "margin")
        assert len([a for a in e._records if a["panel"] == "transfer"]) == 4
        if guard != "margin":
            assert f["exact"][guard]["lost"] == 1
            with pytest.raises(RuntimeError, match="blocked"):
                e.generate(["1"])
            assert len(e.generate(["1"], original=True)) == 1
            with pytest.raises(ValueError, match="blocked"):
                e.export(tmp_path / "x.safetensors")
        bad = copy.deepcopy(r)
        bad["transfer"]["format"]["exact"]["first"]["initial"] = 0
        with pytest.raises(ValueError):
            validate_report(bad)
        if guard == "stopped":
            # Exercise legacy 2.4 arithmetic without the newer joint certificate.
            legacy = copy.deepcopy(r)
            del legacy["settings"]["transfer_guard"]
            del legacy["transfer"]["format"]["exact"]
            del legacy["transfer"]["format"]["emission"]
            legacy["accepted"] = True
            legacy["reasons"] = []
            validate_report(legacy)
            q = legacy["transfer"]["format"]["readout"]
            q.update(gained=1, lost=1)
            with pytest.raises(ValueError):
                validate_report(legacy)


def tiny_case(tmp_path):
    from test_generative import tiny

    path = tiny(tmp_path)
    # Retain the fixture vocabulary size. Give two unused numeric tokens letter names.
    p = path / "tokenizer.json"
    tok = json.loads(p.read_text())
    vocab = tok["model"]["vocab"]
    vocab["A"] = vocab.pop("48")
    vocab["B"] = vocab.pop("49")
    p.write_text(json.dumps(tok))
    # Give the random transformer one pre-existing skill by fitting its output
    # head to two old prompts. The unified loop uses real generation throughout.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    net = AutoModelForCausalLM.from_pretrained(path).eval()
    tok = AutoTokenizer.from_pretrained(path)
    with torch.no_grad():
        old = tok(["more 0 red", "more 1 red"], return_tensors="pt").input_ids
        h = net.model(old).last_hidden_state[:, 1:, :].reshape(4, -1)
        net.lm_head.weight[vocab["red"]].copy_(
            torch.linalg.pinv(h) @ torch.tensor([8.0, 0.0, 8.0, 0.0])
        )
        net.lm_head.weight[vocab["<eos>"]].copy_(
            torch.linalg.pinv(h) @ torch.tensor([0.0, 8.0, 0.0, 8.0])
        )
    net.save_pretrained(path, safe_serialization=True)
    spec = example_spec()
    for i, r in enumerate(spec["records"]):
        r["text"] = str(i)

    def render(text, instruction, labels, layout):
        return " ".join(
            [
                {"last": "red", "first": "blue", "bracket": "green"}[layout],
                text,
                "A" if labels[0] == "Deliver" else "B",
            ]
        )

    from test_generative import rows

    p = dict(
        anchors=rows(32) + rows(36) + rows(40),
        validation={"old": [dict(prompt="more 0", answer="red")]},
        test={"old": [dict(prompt="more 1", answer="red")]},
    )
    task = RSI.binary(**spec, render=render, protection=p)
    return task, path, dict(depth=1, rank=2, steps=1, rounds=2, batch=4)


def test_unified_tiny_model_no_scripted_outcomes(tmp_path):
    task, path, cfg = tiny_case(tmp_path)

    def run(mode, **kw):
        return task.run(
            path, mode=mode, out=tmp_path / mode, device="cpu", settings=cfg, **kw
        )

    p = run("forecast", preview=True)
    assert p["work"]["updates"] == 0 and p["status"] == "preview"
    assert not (tmp_path / "forecast/report.json").exists()
    for mode in ("output", "supervised", "search"):
        res = run(mode, records=mode == "output")
        assert res["status"] == "blocked" and res["work"]["updates"] == 2
        assert res["all_layout_groups"]["total"] == 6
        views = res["actions_by_layout"]
        assert set(views) == {"last", "first", "bracket"}
        assert all(set(v) == {"Deliver", "Retry"} for v in views.values())
        assert res["actions"] == views["last"]
        assert (
            sum(a["correct"] for a in views["first"].values())
            == res["report"]["transfer"]["first"]["exact"]["stopped"]["correct"]
        )
        report = res["report"]
        validate_report(report)
        assert set(report["rounds"][0]["development"]) == {"first", "bracket"}
        assert not (tmp_path / mode / "skill.safetensors").exists()
        assert (tmp_path / mode / "predictions.jsonl").exists() == (mode == "output")
        if mode == "output":
            directory = tmp_path / mode
            assert task.verify_run(directory)["records"] == 37
            with pytest.raises(ValueError, match="disagree"):
                RSI.example().verify_run(directory)
            assert res["primary_layout"] == "last"
            assert res["layout_changes"]["first"]["retained"]["comparable"] <= 12
            decision = directory / "decision.json"
            original = decision.read_bytes()
            assert task.verify_run(directory)["integrity"] == "bound"
            for key, value in [
                ("seconds", -1),
                ("mode", "search"),
                ("seconds", "1s"),
                ("promoted_rounds", 27),
                ("protection", "synthetic"),
                ("warnings", ["changed"]),
            ]:
                altered = json.loads(original)
                altered[key] = value
                decision.write_text(json.dumps(altered))
                with pytest.raises(ValueError, match="disagree"):
                    task.verify_run(directory)
            decision.write_bytes(original)
            report_path = directory / "report.json"
            before = report_path.read_bytes()
            edited = json.loads(before)
            edited["settings"]["seed"] += 1
            report_path.write_text(json.dumps(edited))
            with pytest.raises(ValueError, match="disagree"):
                task.verify_run(directory)
            report_path.write_bytes(before)
            manifest = directory / "manifest.json"
            saved = manifest.read_bytes()
            manifest.unlink()
            with pytest.raises(ValueError, match="disagree"):
                task.verify_run(directory)
            manifest.write_bytes(saved)
            assert res["learning"]["rounds"][0]["reviewed_pairs"] > 0
            first = json.loads(
                (directory / "predictions.jsonl").read_text().splitlines()[0]
            )
            assert first["original_decode"][0] > 0 and first["original_stopped"] is (
                first["original"] is not None
            )
            assert type(first["original_emitted_token"]) is int
            tampered = json.loads(original)
            tampered["actions_by_layout"]["first"]["Retry"]["lost"] += 1
            decision.write_text(json.dumps(tampered))
            with pytest.raises(ValueError, match="disagree"):
                task.verify_run(directory)
            decision.write_bytes(original)
            with (directory / "predictions.jsonl").open("ab") as f:
                f.write(b" ")
            with pytest.raises(ValueError, match="disagree"):
                task.verify_run(directory)
            assert report["rounds"][0]["review"]["decoded"] == 16
            report["rounds"][0]["review"]["wrong_stopped"] = 100
            with pytest.raises(ValueError):
                validate_report(report)


def test_inspect_coverage_and_real_anchors():
    spec = example_spec()
    for row in spec["records"]:
        if row["split"] == "test":
            row["answer"] = "Deliver"
            row["group"] = "same"
    task = RSI.binary(**spec)
    info = task.inspect()
    assert info["reference_prompts"] == 8 and info["test_groups"] == 1
    assert any("one semantic action in test" in v for v in info["warnings"])
    assert info["actions"]["test"] == dict(Deliver=6, Retry=0)
    info["actions"]["test"]["Retry"] = 1
    assert task.inspect()["actions"]["test"]["Retry"] == 0
    with pytest.raises(ValueError, match="named protected"):
        RSI.binary(
            **spec, protection=dict(anchors=[], validation={"target": []}, test={})
        )


def test_development_layout_veto_and_lock(tmp_path, monkeypatch):
    from test_evolve import make_model, fixture_training
    from test_generative import rows
    from test_predictive_learning import panel

    path, cfg = make_model(tmp_path)
    with Evolve(path, config=replace(cfg, max_ppl=100000), device="cpu") as e:
        args = fixture_training(e, monkeypatch)
        tests = dict(target=rows(28), old=rows(32))
        dev = {"heading": panel(40)}
        common = {k: v for k, v in args.items() if k != "verify"}
        common.update(calibration=rows(20), lessons=rows(36), tests=tests)
        with pytest.raises(ValueError):
            e.preflight(**common, development=dev, transfer=dev)
        e.preflight(**common, development=dev)
        with pytest.raises(ValueError, match="same development"):
            e.fit(**args, development={"other": panel(40)})
        old = e._measure
        calls = []

        def measured(labels):
            if "heading" not in labels:
                return old(labels)
            result = [r[2] for r in labels["heading"]]
            if calls:
                result[0] = None
            calls.append(1)
            return {"heading": result}

        monkeypatch.setattr(e, "_measure", measured)
        before = e.fold.identifier()
        fit = e.fit(**args, development=dev)
        assert not any(r["promoted"] for r in fit["rounds"])
        assert "lost development answers on heading" in fit["rounds"][0]["reasons"]
        assert e.fold.identifier() == before
        report = e.audit(tests)
        validate_report(report)
        report["rounds"][1]["development"]["heading"]["lost"] = 0
        with pytest.raises(ValueError):
            validate_report(report)


def test_unified_generated_example_keeps_key_independent(tmp_path):
    task, path, cfg = tiny_case(tmp_path)
    calls = []

    def reject(key):
        calls.append(key)
        return "B" if int(key[3:]) % 2 else "A"

    with pytest.raises(ValueError, match="verif|disagree"):
        task.run(
            path,
            mode="output",
            device="cpu",
            out=tmp_path / "reject",
            review=reject,
            settings=cfg,
        )
    assert calls and not (tmp_path / "reject/skill.safetensors").exists()


def test_legacy_contradictions_without_overflow():
    from origami.evolve.predictive import validate_transfer

    def check(ok):
        if not ok:
            raise ValueError

    def recount(panel):
        validate_transfer(
            dict(transfer={"view": panel}, settings={}, work={"transfer_pairs": 3}),
            EvolveConfig(),
            check,
            lambda n: type(n) is int and n >= 0,
        )

    summary = dict(
        correct_signal=1,
        same_choice=1,
        wrong_both=1,
        tied_pairs=0,
        mean_signal=0.0,
        mean_abs_offset=1 / 3,
    )
    read = dict(both=1, outside=0, missed=0)
    panel = dict(
        pairs=3,
        initial=1,
        both=1,
        lost=0,
        gained=0,
        ties=0,
        initial_ties=0,
        before=summary.copy(),
        after=summary.copy(),
        readout=dict(before=read.copy(), after=read.copy(), gained=0, lost=0),
    )
    recount(panel)
    bad = copy.deepcopy(panel)
    bad["readout"].update(gained=1, lost=1)
    with pytest.raises(ValueError):
        recount(bad)
    panel["before"]["mean_abs_offset"] = 0.0
    with pytest.raises(ValueError):
        recount(panel)


def test_plan_abstains_before_fit(tmp_path, monkeypatch):
    task, path, cfg = tiny_case(tmp_path)
    original = LearningPlan.stability

    def unstable(self, policy):
        return dict(original(self, policy), supported=False)

    monkeypatch.setattr(LearningPlan, "stability", unstable)
    destination = tmp_path / "abstain"
    r = task.run(path, out=destination, mode="forecast", settings=cfg, device="cpu")
    assert r["status"] == "abstained" and r["work"]["updates"] == 0
    assert [f.name for f in destination.iterdir()] == ["decision.json"]


def test_constant_meaning_vs_constant_letter():
    from origami.evolve.receipts import distribution

    labels = ("keep", "hide")
    rows = [
        dict(panel="target", pair=str(i), original=y, deployed="B")
        for i in range(4)
        for y in "AB"
    ]
    d = distribution(rows, labels)
    assert d["original"]["collapse"] and not d["original"]["constant_letter"]
    assert d["retained"]["constant_letter"] and not d["retained"]["collapse"]
    rows[0]["original"] = None
    assert not distribution(rows, labels)["original"]["collapse"]
    t = RSI.example()
    own = t.layout("bracket")
    own[0]["prompt"] = "changed"
    assert t.layout("bracket")[0]["prompt"] != "changed"


def test_development_baseline_and_failure_record(tmp_path):
    task, path, cfg = tiny_case(tmp_path)
    opts = dict(device="cpu", settings=cfg)
    res = task.run(path, out=tmp_path / "start", baseline=True, **opts)
    assert (
        res["status"] == "ready" and res["work"]["updates"] == 0 and "misses" not in res
    )
    assert "test" not in res and not (tmp_path / "start/report.json").exists()
    broken = task.lesson()
    broken["validation"]["old"][0]["answer"] = "B"
    t = RSI(broken)
    res = t.run(path, out=tmp_path / "bad", baseline=True, samples=1, **opts)
    assert res["status"] == "missing_baseline" and res["misses"][0]["skill"] == "old"
    with pytest.raises(ValueError, match="baseline"):
        t.run(path, out=tmp_path / "fail", **opts)
    assert (
        json.loads((tmp_path / "fail/failure.json").read_bytes())["problem"]
        == "missing_baseline"
    )


def test_scored_and_emitted_views():
    from origami.evolve.layouts import emissions
    from origami.evolve.receipts import warnings

    row = dict(
        original_scored_token=42,
        original_emitted_token=41,
        original_stopped=True,
        original_margin=-0.0625,
        expected_token=41,
        candidate_scored_token=41,
        candidate_emitted_token=42,
        candidate_stopped=False,
        candidate_margin=0.0625,
    )
    e = emissions([row])
    assert e["mismatches"] == 2 and e["near_ties"] == 2 and e["lost"] == 1
    assert any(
        "emitted" in v
        for v in warnings(
            RSI.example(), {}, dict(audit={}, transfer=dict(layout=dict(emission=e)))
        )
    )
