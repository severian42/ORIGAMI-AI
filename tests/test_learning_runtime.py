"""Behavioral contracts for the unified runtime. Only the last test needs torch."""

import json
import numpy as np
import pytest

from origami import EvolveJob, LearningRuntime, compile_course
from origami.evolve.job import _commit, _key
from origami.evolve.runtime import ledger
from origami.evolve.runtime.acquisition import investigate, planner, reconstruct, select
from origami.evolve.runtime.cli import main


def course_items():
    for i, role in enumerate(
        ["protected", "teach", "teach", "practice", "dev", "test", "probe"]
    ):
        cases = [dict(prompt=f"{i} {color}", answer=color) for color in ("blue", "red")]
        if role == "probe":
            cases.insert(1, dict(prompt="also blue", answer="blue"))
        yield dict(
            skill=None if role == "protected" else "color",
            role=role,
            group=f"scenario{i}",
            cases=cases,
        )


def test_course_from_records():
    j = compile_course(course_items(), kinds={"color": "exact"})
    assert [v["change"] for v in j.spec["skills"][0]["probe"]] == [
        "base",
        "same",
        "flip",
    ]
    assert j.spec["schema"] == "origami.job/2"
    LearningRuntime._validate(j)
    j.spec["skills"][0]["dev"][0]["answer"] = "orange"
    with pytest.raises(ValueError, match="changed"):
        LearningRuntime._validate(j)


@pytest.mark.parametrize(
    "mistake", ["reuse", "label", "extra", "single", "price", "skill", "role"]
)
def test_bad_course(mistake):
    data = list(course_items())
    if mistake == "reuse":
        data[-1]["cases"][0]["prompt"] = data[0]["cases"][0]["prompt"]
    if mistake == "label":
        data[1]["cases"][0]["answer"] = "red"
    if mistake == "extra":
        data[1]["gold"] = 1
    if mistake == "single":
        data[1]["cases"].pop()
    if mistake == "price":
        data[1]["cost"] = 9
    if mistake == "skill":
        data[1]["skill"] = "unknown"
    if mistake == "role":
        del data[1]["role"]
    with pytest.raises(ValueError):
        compile_course(data, kinds={"color": "exact"})


def test_geometry_invariance_and_binary_groups():
    x = np.array([[1.0, 0], [-1, 0], [1, 2], [-1, 2]])
    q = np.array([[1.0, 1.0], [-0.8, 1.0]])
    labels = ["on", "off"] * 2
    a, g = reconstruct(x, labels, q)
    assert a == ["on", "off"]
    for mat in (np.array([[0, 3], [-3, 0]]), np.eye(2)):
        b, h = reconstruct(x @ mat + 7, labels, q @ mat + 7)
        assert a == b and np.allclose(g, h)
    rows = [dict(group="g", change=k) for k in ["base", "same", "flip"]]
    assert reconstruct(x, labels, np.array([[2.0, 0], [-0.2, 0], [0.1, 0]]), rows)[
        0
    ] == ["on", "on", "off"]
    with pytest.raises(ValueError):
        reconstruct(x, ["same"] * 4, q)


def test_teaching_history_is_causal():
    trials = [
        dict(
            group=f"g{i}",
            context="answered",
            signals=[i % 2, 0],
            success=[False, i % 2 == 1, i % 2 == 0],
        )
        for i in range(12)
    ]
    args = ([{}, {}], ["x", "x"], [["y", "y"], ["x", "x"], ["z", "z"]], [0.02, 0.9])
    assert [d["action"] for d in select(*args, None)] == ["geometry"] * 2
    assert [d["action"] for d in select(*args, planner([dict(profiles=trials)]))] == [
        "joint",
        "geometry",
    ]


@pytest.mark.parametrize(
    "verdict,expected", [(True, "preserve"), (None, "investigate"), (1, "investigate")]
)
def test_no_evidence_on_unknown_or_correct(verdict, expected):
    class Net:
        work = {}

    result = investigate(
        Net(),
        {},
        "question",
        [],
        "answer",
        verify=lambda *_: verdict,
        authorize=lambda stage, name: stage == "request",
    )
    assert result["evidence"] == [] and result["action"] == expected


def test_denied_investigation_before_any_io(tmp_path):
    path = tmp_path / "never"
    runtime = LearningRuntime("x", directory=path)
    with pytest.raises(PermissionError):
        runtime.review(
            None, "x", "q", verify=lambda *_: True, authorize=lambda *_: False
        )
    assert not path.exists()


def test_public_commands_preserve_compiler(capsys):
    from origami.cli import main as cli
    from origami.studio.cli import main as local

    for command in (cli, local):
        for name, marker in [("runtime", "dashboard"), ("learn", "--update")]:
            with pytest.raises(SystemExit) as exc:
                command([name, "--help"])
            assert exc.value.code == 0 and marker in capsys.readouterr().out


def test_cli_recheck(tmp_path, monkeypatch, capsys):
    path = tmp_path / "course.json"
    assert main(["init", str(path)]) == 0
    monkeypatch.setattr(
        LearningRuntime,
        "recheck",
        lambda self, course: {"sample": course.spec["schema"]},
    )
    assert main(["recheck", str(path), "--run", str(tmp_path), "--model", "local"]) == 0
    assert "origami.job/2" in capsys.readouterr().out


def test_commands(tmp_path):
    f = tmp_path / "init.json"
    assert main(["init", str(f)]) == 0
    LearningRuntime._validate(EvolveJob.from_json(f))
    with pytest.raises(SystemExit):
        main(["init", str(f)])
    with pytest.raises(SystemExit):
        main(["status", "--run", str(tmp_path / "absent")])
    with pytest.raises(ValueError):
        LearningRuntime("x", directory=tmp_path, history="invalid")


def minimal(root):
    state = dict(
        schema="origami.runtime/1",
        binding=dict(base="tiny", backend="hf", settings={}, history="both"),
        active={},
        records=[],
    )
    data = dict(
        identifier="id",
        method="native",
        receipt="receipt",
        adapter=ledger.store(root, b"tiny", ".safetensors"),
        binding=_key(state["binding"]),
        approved=True,
        skill="parent",
        reasons=[],
        previous=[],
        depends={},
    )
    ledger.append(root, state, data)
    key = state["records"][0]
    ledger.append(
        root, state, dict(data, skill="child", previous=[key], depends={"parent": key})
    )
    return state, data


def test_restore_dependency_and_minimal_export(tmp_path):
    state, event = minimal(tmp_path)
    parent, child = state["records"]
    runtime = LearningRuntime("model", directory=tmp_path)
    with pytest.raises(ValueError, match="Dependent"):
        runtime.activate("parent", None)
    assert ledger.load(tmp_path)[0]["active"] == state["active"]
    runtime.activate("child", None)
    with pytest.raises(ValueError):
        runtime.activate("child", parent)
    target = tmp_path / "shipping"
    digest = runtime.export(target)
    doc = json.loads((target / "manifest.json").read_text())
    assert set(doc["routes"]) == {"parent"}
    assert "records" not in doc and "protected" not in doc["routes"]["parent"]
    with pytest.raises(ValueError, match="digest"):
        with runtime.open_bundle("x", target, sha256="wrong"):
            pass
    (target / (event["adapter"] + ".safetensors")).write_bytes(b"edited")
    with pytest.raises(ValueError, match="Changed"):
        with runtime.open_bundle("x", target, sha256=digest):
            pass
    runtime.activate("parent", None)
    with pytest.raises(ValueError):
        runtime.export(tmp_path / "empty")
    runtime.activate("parent", parent)
    runtime.activate("child", child)
    assert ledger.load(tmp_path)[0]["active"] == state["active"]


@pytest.mark.parametrize("variant", ["content", "link", "swap", "reorder", "traversal"])
def test_untrusted_artifact(tmp_path, variant):
    state, event = minimal(tmp_path)
    file = tmp_path / (event["adapter"] + ".safetensors")
    if variant == "content":
        file.write_bytes(b"changed")
    if variant == "link":
        replacement = tmp_path / "outside"
        file.rename(replacement)
        file.symlink_to(replacement)
    if variant == "swap":
        state["active"]["child"] = state["active"]["parent"]
    if variant == "reorder":
        state["records"].reverse()
    if variant == "traversal":
        state["records"][0] = "../../other"
    _commit(tmp_path / "runtime.json", state)
    with pytest.raises(ValueError):
        ledger.load(tmp_path)


def test_full_job_resume_and_recheck(tmp_path):
    pytest.importorskip("torch")
    from test_job50 import trial
    from test_generative import tiny

    model = tiny(tmp_path)
    spec = trial().spec
    spec["schema"] = "origami.job/2"
    spec["settings"].update(mode="adaptive", review_budget=1)
    for j, skill in enumerate(spec["skills"]):
        skill["probe"] = [
            dict(
                group=f"p{j}",
                cost=1,
                prompt=f"{21+j} {word} answer",
                answer=word,
                change=t,
            )
            for word, t in [("red", "base"), ("blue", "flip")]
        ]
    job = EvolveJob(spec)
    home = tmp_path / "home"
    runtime = LearningRuntime.from_pretrained(model, directory=home, backend="hf")
    assert runtime.history == "reset"
    assert runtime.inspect(job)["required_updates"] == 2
    assert len(runtime.learn(job, pause_after=1)["lessons"]) == 1
    with pytest.raises(ValueError):
        runtime.verify(job)
    done = runtime.learn(job)
    assert runtime.learn(job) == done
    assert runtime.verify(job) == ["route0", "route5"]
    with pytest.raises(ValueError):
        LearningRuntime(model, directory=home, history="both").learn(job)
    assert runtime.dashboard(tmp_path / "report.html").exists()
    assert "0 red answer" not in (tmp_path / "report.html").read_text()
    with runtime.serve() as ask:
        with pytest.raises(ValueError):
            ask("missing", ["answer"])
    with pytest.raises(RuntimeError, match="closed"):
        ask(None, ["answer"])
    assert set(runtime.recheck(job)) == set(done["active"])
    state, entries = ledger.load(home)
    last = entries[state["records"][-1]]
    last["acquisition"]["spent"] += 1
    key = ledger.store(home, json.dumps(last).encode(), ".json")
    state["records"][-1] = key
    if last["approved"]:
        state["active"][last["skill"]] = key
    _commit(home / "runtime.json", state)
    with pytest.raises(ValueError, match="acquisition"):
        runtime.verify(job)
