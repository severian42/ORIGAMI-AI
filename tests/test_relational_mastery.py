"""Independent checks on course contracts, rehearsal, preservation and transfer."""

from dataclasses import asdict, replace
import json
import pytest

from origami import (
    EvolveJob,
    LearningOutcome,
    LearningRuntime,
    RelationalMasteryGate,
    verify_compounding,
)
from origami.evolve.runtime import ledger
from origami.evolve.runtime.cli import main
from origami.evolve.runtime.mastery import (
    choose_rehearsal,
    rehearsal_weights,
    replay_guard,
    verify_replay,
)
from origami.evolve.runtime.starter import starter
from origami.evolve.job import _key


def panel():
    return starter().spec["skills"][1]["test"]


def answers(rows):
    return [x["answer"] for x in rows]


@pytest.mark.parametrize("x", [0, -1, 1.1, True, float("nan"), float("inf"), None])
def test_threshold(x):
    with pytest.raises(ValueError):
        RelationalMasteryGate(x)


def test_selector_and_joint_threshold():
    rows = panel()
    y = answers(rows)
    assert y == ["yes", "no"] * 5 + ["no", "yes"]
    perfect = RelationalMasteryGate().evaluate(rows, y)
    assert perfect["passed"] and all(perfect["counts"].values())
    left = y[:10] + y[8:10]
    profile = RelationalMasteryGate().evaluate(rows, left)
    assert profile["counts"] == dict(
        wording=1, reversal=1, irrelevant=0, composition=0, complete=0
    )
    other = [
        {**q, "prompt": "Other " + q["prompt"], "group": "Other " + q["group"]}
        for q in rows
    ]
    assert RelationalMasteryGate(0.5).evaluate(rows + other, left + y)["passed"]
    assert not RelationalMasteryGate().evaluate(rows + other, left + y)["passed"]
    assert not RelationalMasteryGate().evaluate(rows, ["yes"] * 12)["counts"][
        "reversal"
    ]
    assert not RelationalMasteryGate().evaluate(rows, y[1::-1] + y[2:])["passed"]
    assert not RelationalMasteryGate().evaluate(rows, [None] * 12)["passed"]


@pytest.mark.parametrize("i", range(12))
def test_each_response_can_veto(i):
    rows = panel()
    y = answers(rows)
    y[i] = y[i ^ 1]
    assert not RelationalMasteryGate().evaluate(rows, y)["passed"]


def test_schema_and_dependencies():
    gate = RelationalMasteryGate()
    for idx, k, v in [
        (10, "answer", "yes"),
        (4, "prompt", " "),
        (1, "group", "other"),
        (1, "prompt", panel()[0]["prompt"]),
    ]:
        rows = panel()
        rows[idx][k] = v
        with pytest.raises(ValueError):
            gate.evaluate(rows, answers(rows))
    with pytest.raises(ValueError):
        gate.evaluate(panel(), [])
    with pytest.raises(ValueError):
        gate.evaluate(panel()[:-1], [])
    with pytest.raises(ValueError):
        gate.evaluate(panel() * 2, [None] * 24)
    job = starter()
    gate.validate(job, adaptive=True)
    job.spec["skills"][1]["depends"] = []
    with pytest.raises(ValueError, match="earlier"):
        gate.validate(job)
    with pytest.raises(ValueError, match="mastery course"):
        LearningRuntime("unused", directory=".", history="mastery")


def test_adaptation_uses_past_development_only():
    assert choose_rehearsal([]) is None
    flags = [True] * 12
    past = [
        dict(
            training=dict(dev=dict(flags=flags)), candidate=dict(outputs=["wrong"] * 12)
        )
    ]
    assert choose_rehearsal(past) is None
    flags[7] = False
    v = choose_rehearsal(past)
    assert v == 3
    assert rehearsal_weights(dict(teach=[0] * 24), v) == [1, 1, 1, 3, 1, 1] * 2


def test_replay_checks_actual_text_and_digest(monkeypatch, tmp_path):
    job = starter()
    run = _key([job.fingerprint, job.versions])
    old = answers(job.spec["skills"][0]["test"])
    e = dict(
        run=run,
        skill="permission",
        approved=True,
        candidate=dict(outputs=old, n=len(old)),
    )
    entries = {"first": e}
    active = {"permission": "first"}
    monkeypatch.setattr(ledger, "predict", lambda *x: old)
    replay = replay_guard(tmp_path, None, active, entries, job)
    next_event = dict(replay=replay, depends=active, skill="mail")
    verify_replay(next_event, entries, job, run)
    with pytest.raises(ValueError, match="prerequisite"):
        verify_replay(dict(next_event, depends={}), entries, job, run)
    replay["permission"]["count"] -= 1
    with pytest.raises(ValueError, match="replay"):
        verify_replay(next_event, entries, job, run)
    monkeypatch.setattr(ledger, "predict", lambda *x: ["no"] * 12)
    with pytest.raises(RuntimeError, match="changed"):
        replay_guard(tmp_path, None, active, entries, job)


def grid(treatment):
    return [
        LearningOutcome(
            model=m,
            order=o,
            stage=j,
            skill=str(j if o == "f" else 9 - j),
            history="adaptive" if treatment else "first",
            panel="same",
            budget="fixed",
            families=8,
            solved=(4 if j <= 5 else 6) if treatment else 2,
            wrong=5 if treatment else 10,
            unanswered=0,
            acquired=2 if treatment else 1,
            dev_pairs=4,
            inherited=treatment,
            emphasis=treatment,
            retained=True,
        )
        for m in ("a", "b")
        for o in ("f", "r")
        for j in range(1, 9)
    ]


def test_new_pairs_and_abstentions():
    rows = panel()
    y = answers(rows)
    y[-1] = None
    record = LearningOutcome.measure(
        model="a",
        order="forward",
        stage=3,
        skill="mail",
        history="weights",
        rows=rows,
        outputs=y,
        budget={"steps": 1},
        dev_before=[True, True, True, False],
        dev_after=[True] * 4,
        inherited=True,
        emphasis=False,
        retained=True,
    )
    assert (record.acquired, record.wrong, record.unanswered, record.solved) == (
        1,
        0,
        1,
        0,
    )
    with pytest.raises(ValueError):
        replace(record, solved=1)


def test_compounding_positive_and_negative_controls():
    a, b = grid(True), grid(False)
    result = verify_compounding(a, b, require_emphasis=True)
    assert result["passed"] and result["clusters"] == 8 and result["points"] == 37.5
    assert result == verify_compounding(reversed(a), b, require_emphasis=True)
    for failure, change in [
        ("retained", dict(retained=False)),
        ("adapted", dict(emphasis=False)),
        ("newly_acquired", dict(acquired=1)),
        ("growing", dict(solved=4)),
        ("repeated_transfer", dict(inherited=False)),
        ("no_extra_errors", dict(wrong=11)),
    ]:
        trial = verify_compounding(
            [replace(x, **change) for x in a], b, require_emphasis=True
        )
        assert not trial["passed"] and not trial["checks"][failure]


def test_unmatched_claims_are_rejected():
    a, b = grid(True), grid(False)
    for invalid in (
        a,
        a[:-1],
        b + b,
        b[:-1],
        [],
        *[
            [replace(b[0], **{key: "other"}), *b[1:]]
            for key in ("panel", "budget", "skill")
        ],
    ):
        with pytest.raises(ValueError):
            verify_compounding(a, invalid)
    with pytest.raises(ValueError):
        verify_compounding(a[:-1], b[:-1])


def test_cli(tmp_path, capsys):
    course = tmp_path / "course.json"
    assert main(["init", str(course), "--mastery"]) == 0
    job = EvolveJob.from_json(course)
    LearningRuntime._validate(job)
    RelationalMasteryGate().validate(job, adaptive=True)
    capsys.readouterr()
    paths = [tmp_path / f"{flag}.json" for flag in (True, False)]
    for path, flag in zip(paths, (True, False)):
        path.write_text(json.dumps([asdict(r) for r in grid(flag)]))
    assert main(["compare", *map(str, paths), "--require-emphasis"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    assert main(["compare", *map(str, reversed(paths))]) == 2


def test_tiny_torch_mastery_and_independent_regrade(tmp_path):
    pytest.importorskip("torch")
    from test_generative import tiny

    spec = starter().spec
    spec["settings"].update(
        stop="eos", context=64, steps=1, rounds=1, batch=4, tokens=2, depth=1, rank=2
    )
    for i, skill in enumerate(spec["skills"]):
        for j, role in enumerate(("teach", "practice", "dev", "test")):
            for k, row in enumerate(skill[role]):
                row["prompt"] = f"{i} {j} {k} answer"
                row["answer"] = {"yes": "red", "no": "blue"}[row["answer"]]
    job = EvolveJob(spec)
    home = tmp_path / "home"
    runtime = LearningRuntime(
        tiny(tmp_path),
        directory=home,
        backend="hf",
        history="mastery",
        mastery=RelationalMasteryGate(),
    )
    runtime.learn(job, pause_after=1)
    with pytest.raises(ValueError, match="complete course"):
        runtime.verify(job)
    result = runtime.learn(job)
    assert runtime.verify(job) == ["permission", "mail"]
    assert runtime.learn(job) == result
    path = tmp_path / "summary.html"
    runtime.dashboard(path)
    assert "Rehearsal emphasis" in path.read_text()
    state, entries = ledger.load(home)
    event = entries[state["records"].pop()]
    event["mastery"]["counts"]["complete"] += 1
    ledger.append(home, state, event)
    with pytest.raises(ValueError, match="relational mastery"):
        runtime.verify(job)


def test_example_dry_run_and_split_isolation(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    directory = Path(__file__).resolve().parents[1] / "examples" / "mastery91"

    def load(key):
        spec = importlib.util.spec_from_file_location(key, directory / (key + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, key, module)
        spec.loader.exec_module(module)
        return module

    course = load("course")
    load("study")
    audit = load("audit")
    assistant = load("assistant")
    load("results")
    job = course.lesson()
    RelationalMasteryGate(0.5).validate(job, adaptive=True)
    used = {
        row["prompt"]
        for s in job.spec["skills"]
        for role in ("teach", "practice", "dev", "test")
        for row in s[role]
    }
    for task in [course.BASE, *course.TASKS]:
        rows = audit.external(task)
        assert not used.intersection(r["prompt"] for r in rows)
        assert len(rows) == 96
        assert RelationalMasteryGate().evaluate(rows, answers(rows))["passed"]
    assert assistant.propose(None, [], "alerts", "mute")["status"] == "defer"
    assert (
        assistant.propose(lambda *_: ["maybe"], ["alerts"], "alerts", "mute")["status"]
        == "defer"
    )
    assert not assistant.propose(lambda *_: ["no"], ["alerts"], "alerts", "mute")[
        "enabled"
    ]
    left = assistant.challenge(
        lambda *_: ["yes", "no"] * 6, ["alerts"], "alerts", ["notify", "mute"]
    )
    assert not left["passed"] and left["checks"]["composition"] == 0
    carrier = load("carrier")
    both = panel()
    prior = answers(both)
    latest = prior.copy()
    latest[-1] = "no"
    loss = carrier.compare(both, prior, latest)
    assert loss["lost"] == loss["families_lost"] == 1 and not loss["fixed"]
    with pytest.raises(ValueError):
        carrier.compare(both, prior, latest[:-1])


def test_prior_public_gate_is_still_available():
    import origami
    from origami import evolve
    from origami.evolve.mastery import MasteryGate

    assert evolve.MasteryGate is MasteryGate
    assert evolve.RelationalMasteryGate is origami.RelationalMasteryGate
    assert evolve.RelationalMasteryGate is not MasteryGate
    assert evolve.__all__.count("MasteryGate") == 1
    assert evolve.__all__.count("RelationalMasteryGate") == 1
