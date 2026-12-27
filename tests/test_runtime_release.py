"""Public release contracts from the external field audit. No model downloads."""

from copy import deepcopy
import json
import numpy as np
import pytest

from origami import EvolveJob, LearningRuntime, RelationalMasteryGate
from origami.learning.trainer import normalize
from origami.evolve.episodes import assess, generate
from origami.evolve.job import _key
from origami.evolve.runtime import external, inspection, reporting
from origami.evolve.runtime.acquisition import readout
from origami.evolve.runtime.cli import main
from origami.evolve.runtime.mastery import gate_reasons
from origami.evolve.runtime.workshop import workshop


def test_decimal_boundaries():
    course, _ = workshop()
    skill = course.spec["skills"][0]
    rows = [
        dict(row, group=f"{i}-{row['group']}", prompt=f"{i} {row['prompt']}")
        for i in range(25)
        for row in skill["test"][:12]
    ]
    gate = RelationalMasteryGate(0.28)
    y = [r["answer"] if i < 7 * 12 else None for i, r in enumerate(rows)]
    actual = gate.evaluate(rows, y)
    assert actual["required"] == 7 and actual["passed"]
    assert not gate.evaluate(rows, [None] + y[1:])["passed"]
    legacy, blocked = gate_reasons(
        gate, dict(skill, test=rows), dict(outputs=y), [], legacy=True
    )
    assert legacy["required"] == 8 and blocked
    assert reporting.eligible(
        dict(correct=14, n=50, both=7), dict(min_accuracy=0.28, min_pairs=0.28)
    )


def test_readiness_empty_partial_disabled_and_bundle(tmp_path, capsys):
    from test_learning_runtime import minimal

    runtime = LearningRuntime("x", directory=tmp_path)
    assert not runtime.readiness(["child"])["ready"]
    assert main(["ready", "--run", str(tmp_path), "--require", "child"]) == 2
    assert json.loads(capsys.readouterr().out)["readiness"]["available"] == 0
    for invalid in ("child", [], ["child", "child"], ["bad role"], [None]):
        with pytest.raises(ValueError):
            runtime.readiness(invalid)
    state, _ = minimal(tmp_path)
    needed = ["parent", "child"]
    assert runtime.readiness(needed)["ready"]
    runtime.activate("child", None)
    report = runtime.readiness(needed + ["new"])
    assert [d["status"] for d in report["fields"].values()] == [
        "active",
        "disabled",
        "missing",
    ]
    for action in ("serve", "export"):
        with pytest.raises(ValueError, match="child"):
            if action == "export":
                runtime.export(tmp_path / "no", required=needed)
            else:
                with runtime.serve(required=needed):
                    pytest.fail()
    assert not (tmp_path / "no").exists()
    runtime.activate("child", state["records"][-1])
    out = tmp_path / "bundle"
    sha = runtime.export(out, required=needed)
    assert json.loads((out / "manifest.json").read_text())["required"] == needed
    with pytest.raises(ValueError, match="another"):
        with runtime.open_bundle("x", out, sha256=sha, required=["another"]):
            pytest.fail()


def test_partial_rejection_and_stale_attempt():
    blocked = dict(
        skill="b",
        approved=False,
        reasons=["disabled dependency"],
        depends={},
        qualification=dict(dependencies=["a"]),
    )
    entries = {"one": blocked}
    info = reporting.coverage({}, entries, ["b"])["fields"]["b"]
    assert info["status"] == "blocked" and info["blocked_at_attempt"] == ["a"]
    entries["prior"] = dict(blocked, approved=True, reasons=[])
    entries["latest"] = blocked
    assert reporting.coverage({"b": "prior"}, entries, ["b"])["ready"]


def test_generate_and_receiver_are_peer_independent():
    class Net:
        _runtime_single = True

        def generate(self, prompts, *, original):
            return ["yes" if len(prompts) == 1 else "no"] * len(prompts)

        def relation_states(self, prompts, original):
            assert original and len(prompts) == 1
            return np.array([[1.0, 0.0]])

    net = Net()
    prompts = ["apple", "apple", "plum"]
    head = {"labels": ["yes", "no"], "weights": np.eye(2), "bias": np.zeros(2)}
    for call in (
        lambda q: generate(net, q),
        lambda q: generate(net, q, original=True),
        lambda q: readout(net, head, q),
    ):
        assert inspection.shape_check(call, prompts, ["yes"] * 3)["passed"]
    net._runtime_single = False
    result = inspection.shape_check(
        lambda q: generate(net, q), prompts, ["no", "yes", "yes"]
    )
    assert result["changed"] == dict(
        qualification=[1], mixed=[1, 2, 3], reversed=[1, 2, 3], repeated=[1, 2, 3]
    )


def test_rejection_math_and_costs():
    job, _ = workshop()
    skill = job.spec["skills"][0]
    rows = skill["test"]

    def grade(outputs):
        return assess(skill, rows, outputs, None)

    y = [r["answer"] for r in rows]
    predicted = grade(["wrong", "wrong"] + y[2:])
    base = grade([None] * len(rows))
    t = dict(
        dev=predicted,
        initial_dev=predicted,
        effective_norm=0.01,
        seconds=2,
        rounds=[dict(round=1, review={}, draws=[[], []], new=[], promoted=False)],
    )
    e = dict(
        skill="print",
        method="native",
        approved=False,
        training=t,
        baseline=base,
        reader_dev=predicted,
        candidate=predicted,
        parent="old",
        verifier="exact",
        forced_loss=0,
        forced=["a", "b"],
        protected=["a", "b"],
        qualification=dict(protected_flags=[True, True], kind="exact", dependencies=[]),
        depends={},
        seconds=3,
        work=dict(updates=2),
        acquisition=dict(spent=0, trials=[], admitted=[]),
    )
    info = reporting.details(e, job.settings)
    assert info["gates"]["harm"] == dict(
        actual=2, total=24, passed=False, operator="<=", limit=0, kind="exact"
    )
    assert info["transitions"]["new_wrong"] == 2 and info["transitions"]["lost"] == 0
    assert info["learning"]["native_gain"] == 0
    assert info["transitions"]["problem_pairs"] == [1]
    assert list(reporting.paired({"key": e}))[0]["before"] == "withheld"
    legacy = reporting.costs({"key": e})["totals"]
    assert legacy["rejected_updates"] == 2 and legacy["measured_seconds"] is None
    e.update(
        setup=dict(work=dict(updates=0), resume=True, seconds=1),
        replay_seconds=0.3,
        replay_work=dict(updates=0),
    )
    total = reporting.costs({"key": e})["totals"]
    assert (
        total["measured_seconds"] == 4
        and total["resume"] == 1
        and total["unretained_updates"] == 2
    )
    assert total["measured_work"] == {"updates": 2}
    change = reporting.transitions(grade(y), grade([None, "wrong"] + y[2:]))
    assert (change["new_wrong"], change["lost"], change["withheld"]) == (1, 2, 1)


def test_workshop_and_recount(tmp_path):
    root = tmp_path / "shop"
    assert main(["workshop", str(root)]) == 0
    job = EvolveJob.from_json(root / "course.json")
    RelationalMasteryGate().validate(job, adaptive=True)
    panel = json.loads((root / "external.json").read_text())
    required = external.validate(panel)
    assert required == ["print", "courier"]
    rows = [
        dict(
            id=c["id"],
            skill=k,
            frozen=None,
            active=v["expected"] if k == "print" else None,
        )
        for c in panel["cases"]
        for k, v in c["fields"].items()
    ]
    saved = dict(
        schema="origami.external/1",
        panel=_key(panel),
        rows=rows,
        readiness=reporting.coverage({"print": "r"}, {}, required),
    )
    summary = external.score(panel, saved)
    assert summary["active"]["totals"]["complete"] == 0
    assert summary["active"]["totals"]["unavailable"] == 16
    assert summary["frozen"]["totals"]["unknown_withheld"] == 4
    assert summary["baseline"]["totals"]["complete"] == 4
    path = tmp_path / "record.json"
    path.write_text(json.dumps(dict(saved, summary=summary)))
    assert main(["recount", str(root / "external.json"), str(path)]) == 0
    path.write_text(json.dumps(dict(saved, summary={})))
    with pytest.raises(SystemExit):
        main(["recount", str(root / "external.json"), str(path)])
    with pytest.raises(ValueError):
        external.score(panel, dict(saved, rows=rows[:-1]))
    with pytest.raises(ValueError):
        external.validate(
            panel,
            seen=[
                _key(
                    (
                        "prompt",
                        normalize(panel["cases"][0]["fields"]["print"]["prompt"]),
                    )
                )
            ],
        )
    altered = deepcopy(panel)
    altered["cases"][0]["fields"].pop("print")
    with pytest.raises(ValueError):
        external.validate(altered)


def test_invalid_groups_and_context():
    job, _ = workshop()
    bad = deepcopy(job.spec)
    bad["protected"][1]["group"] = "other"
    with pytest.raises(ValueError, match="protected row 2, group 'other'"):
        EvolveJob(bad)
    job.spec["skills"][1]["test"][10]["answer"] = "yes"
    job.spec["skills"][1]["test"][11]["answer"] = "no"
    with pytest.raises(ValueError, match="courier test.*Group"):
        RelationalMasteryGate().validate(job)


def test_missing_extra(monkeypatch, capsys):
    monkeypatch.setattr(inspection, "find_spec", lambda _: None)
    assert main(["doctor", "--backend", "mlx"]) == 2
    assert json.loads(capsys.readouterr().out)["stage"] == "packages"


def test_verify_and_resume_metadata(tmp_path):
    pytest.importorskip("torch")
    from test_generative import tiny
    from test_job50 import trial
    from origami.evolve.runtime import ledger

    spec = trial().spec
    spec["schema"] = "origami.job/2"
    spec["settings"].update(mode="adaptive", review_budget=0)
    for skill in spec["skills"]:
        skill["probe"] = []
    course = EvolveJob(spec)
    root = tmp_path / "ledger"
    runtime = LearningRuntime(tiny(tmp_path), directory=root, backend="hf")
    first = runtime.learn(course, pause_after=1)
    assert first["costs"]["totals"]["resume"] == 0
    result = runtime.learn(course)
    assert result["costs"]["totals"]["resume"] == 1
    assert result["costs"]["totals"]["measured_work"]["updates"] == 2
    assert result["costs"]["totals"]["replay_work"]["updates"] == 0
    assert len(runtime.paired_results(course)) == sum(
        len(s["test"]) for s in spec["skills"]
    )
    assert result == runtime.learn(course)
    state, entries = ledger.load(root)
    event = entries[state["records"].pop()]
    event["qualification"]["protected_flags"][0] = not event["qualification"][
        "protected_flags"
    ][0]
    ledger.append(root, state, event)
    with pytest.raises(ValueError, match="qualification context"):
        runtime.verify(course)


def test_guarded_cli_before_export(tmp_path, capsys):
    from test_learning_runtime import minimal

    minimal(tmp_path)
    path = tmp_path / "snapshot"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "export",
                "--run",
                str(tmp_path),
                "--require",
                "missing",
                "--out",
                str(path),
            ]
        )
    assert exc.value.code == 2 and "missing" in capsys.readouterr().err
    assert not path.exists()


def test_public_group_errors():
    from origami import compile_course

    bad = dict(skill="mail", role="unknown", group="m42", cases=[])
    with pytest.raises(ValueError, match="mail unknown group 'm42'"):
        compile_course([bad], kinds={"mail": "exact"})


def test_harm_for_pickup_is_observed_write():
    from origami.evolve.continual import harm

    values = dict(
        flags=[False, False, False, False], outputs=["ask", "wait", None, "nonsense"]
    )
    assert harm(dict(verifier="pickup"), values) == 0
    assert harm(dict(verifier="exact"), values) == 3


def test_cli_summary_separates_missing_unknowns_from_zero():
    coverage = reporting.coverage({}, {}, ["readiness"])
    result = reporting.headline(dict(readiness=coverage, lessons=[], active={}))
    assert result["available"] == 0 and result["required"] == 1
    assert result["unknown"] is None and result["unknown_answered"] is None
    external_report = dict(
        readiness=coverage,
        summary={
            "active": {"totals": dict(unknown=2, unknown_answered=0, unavailable=4)}
        },
    )
    assert reporting.headline(external_report)["unknown_answered"] == 0


def test_readiness_is_a_valid_route_name(monkeypatch, tmp_path):
    monkeypatch.setattr(LearningRuntime, "activate", lambda *_: None)
    monkeypatch.setattr(
        LearningRuntime, "report", lambda _: dict(active={"readiness": "digest"})
    )
    assert (
        main(
            [
                "enable",
                "--skill",
                "readiness",
                "--revision",
                "digest",
                "--run",
                str(tmp_path),
            ]
        )
        == 0
    )


def test_documented_two_field_guard(tmp_path):
    from pathlib import Path
    import re

    doc = (Path(__file__).resolve().parents[1] / "docs" / "READINESS.md").read_text()
    examples = re.findall(r"```python\n(.*?)\n```", doc, flags=re.S)
    for block in examples:
        compile(block, "READINESS.md", "exec")
    renderer = next(block for block in examples if "def draft(" in block)
    scope = {}
    exec(renderer, scope)
    path = tmp_path / "renderer.py"
    path.write_text(renderer)
    digest = scope["receipt"]("bundle", path)
    path.write_text(renderer + "\n")
    assert digest != scope["receipt"]("bundle", path)
    ticket = dict(
        id="Z17",
        revision=2,
        print=dict(confirmed=True, text="approved"),
        courier=dict(confirmed=True, text="pickup"),
    )
    register = dict(id="Z17", revision=2, print="yes", courier="no")

    def ask(skill, prompts):
        assert len(prompts) == 1
        return [register[skill]]

    assert scope["draft"](ask, ticket, register) == dict(print="yes", courier="no")
    assert scope["draft"](ask, ticket, dict(register, print="no")) is None
    ticket["print"]["confirmed"] = False
    assert scope["draft"](lambda *_: pytest.fail(), ticket, register) is None
    fields = {"print": "A", "courier": "B"}
    record = dict(
        readiness=dict(
            ready=True, fields={k: dict(revision=v) for k, v in fields.items()}
        ),
        summary=dict(
            active=dict(
                fields={k: dict(unknown=1) for k in fields},
                totals=dict(
                    unknown_answered=0, unavailable=0, complete=12, answerable=12
                ),
            )
        ),
    )
    scope["check_panel"](record, fields)
    with pytest.raises(ValueError):
        scope["check_panel"](record, {"print": "A"})
    record["summary"]["active"]["totals"]["unknown_answered"] = 1
    with pytest.raises(ValueError):
        scope["check_panel"](record, fields)
