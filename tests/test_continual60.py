"""Offline acceptance tests, with one optional real PyTorch model."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from origami import EvolveJob
from origami.evolve.continual import (
    TRACKS,
    choose,
    guard,
    harm,
    parent,
    similarity,
    identifiers,
)
from origami.evolve.job import _commit, _key, _load
from origami.evolve.job_cli import continual_starter, main


def test_front_door_and_source_logs(tmp_path):
    dest = tmp_path / "lesson.json"
    assert main(["init", str(dest), "--continual"]) == 0
    assert main(["inspect", str(dest)]) == 0
    s = EvolveJob.from_json(dest).spec
    assert s["schema"] == "origami.job/2"
    items = []
    for part in ["protected", "teach", "practice", "dev", "test", "probe"]:
        data = s["protected"] if part == "protected" else s["skills"][0][part]
        for g in dict.fromkeys(x["group"] for x in data):
            records = [r for r in data if r["group"] == g]
            base = dict(
                role=part, skill=None if part == "protected" else "dispatch", group=g
            )
            if part == "probe":
                items.append(dict(base, variants=records))
            else:

                def corrected(r):
                    return dict(
                        prompt=r["prompt"],
                        verified_answer=r["answer"],
                        model_guess="wrong",
                    )

                items.append(
                    dict(
                        base,
                        case=corrected(records[0]),
                        counterfactual=corrected(records[1]),
                    )
                )
    path = tmp_path / "logs.jsonl"
    path.write_text("\n".join(map(json.dumps, items)))
    j = EvolveJob.from_feedback(
        path, kinds={"dispatch": "pickup"}, settings=s["settings"]
    )
    assert j.spec == s
    assert j.fingerprint == continual_starter().fingerprint
    assert len(identifiers(s)) > len(items)
    with pytest.raises(KeyError):
        del items[0]["case"]["verified_answer"]
        EvolveJob.from_feedback(items, kinds={"dispatch": "pickup"})


@pytest.mark.parametrize(
    "field,value",
    [
        ("cost", 0),
        ("cost", 2),
        ("change", "same"),
        ("group", "unit-A"),
        ("prompt", "Parcel A. Reserve its pickup.\nAction:"),
        ("answer", "book O"),
    ],
)
def test_bad_scenario(field, value):
    s = continual_starter().spec
    s["skills"][0]["probe"][2][field] = value
    with pytest.raises(ValueError):
        EvolveJob(s)


@pytest.mark.parametrize(
    "field,v",
    [
        ("mode", "study"),
        ("review_budget", -1),
        ("max_lost", True),
        ("harm_weight", float("nan")),
        ("max_harm", -1),
    ],
)
def test_bad_settings(field, v):
    s = continual_starter().spec
    s["settings"][field] = v
    with pytest.raises(ValueError):
        EvolveJob(s)


def test_identical_dev_separating_question_and_label_budget():
    job = continual_starter()
    s = job.spec["skills"][0]
    cfg = dict(job.settings, review_budget=1)
    truth = [r["answer"] for r in s["probe"]]
    bad = truth[:]
    bad[-1] = bad[-2]
    arms = {
        k: dict(dev=dict(correct=4, n=4, both=2), probe=truth if k == "full" else bad)
        for k in ("prompt", "calibrate", "preserve", "full")
    }
    called = set()
    refs = {r["prompt"]: r["answer"] for r in s["probe"]}

    def oracle(p, y):
        called.add(p)
        return refs[p] == y

    outcome = choose(s, arms, "full", "active", cfg, oracle)
    assert outcome["spent"] == 1 and outcome["choice"] == "full"
    assert outcome["reviews"][0]["group"] == "probe-R"
    assert called == {r["prompt"] for r in s["probe"][-3:]}
    assert choose(s, arms, "full", "fixed", cfg, None)["choice"] == "preserve"
    assert choose(s, arms, "full", "none", cfg, None)["choice"] == "preserve"
    original = deepcopy(s)
    original["probe"][0]["answer"] = "drop O"
    assert choose(original, arms, "full", "active", cfg, oracle) == outcome
    for row in original["probe"]:
        row["cost"] = 2
    assert choose(original, arms, "full", "active", cfg, None)["spent"] == 0


def test_geometry_and_parent_intervention():
    a = [[1.0, 0.0], [0.0, 1.0]]
    assert similarity(a, [[0.0, -1.0], [-1.0, 0.0]]) == pytest.approx(1.0)
    assert similarity([[1.0, 0.0]], [[0.0, 1.0]]) == 0
    eligible = dict(effective_norm=0.01, dev=dict(correct=4, n=4, both=2))
    h = [
        dict(name=k, axes=[x], arms=dict.fromkeys(TRACKS, eligible))
        for k, x in zip(("a", "b"), a)
    ]
    for t, k in (
        ("full", "a"),
        ("weights", "a"),
        ("anchor", "a"),
        ("recent", "b"),
        ("shuffled", "b"),
    ):
        assert (
            parent(
                h,
                [a[0]],
                t,
                0,
                dict(continual_starter().settings, inheritance="geometry"),
            )["name"]
            == k
        )
    assert parent(h, a, "reset", 0, {}) is None
    h[0]["arms"]["full"] = dict(eligible, effective_norm=0.0)
    assert parent(h, [a[0]], "full", 0, continual_starter().settings)["name"] == "b"


def test_guard_fails_closed():
    def serve(n, p):
        return ["ok", "ok", "", None, "bad"]

    def validator(route, p, y):
        if p == "2":
            raise LookupError
        return True if p == "1" else 1

    result = guard(serve, validator)("skill", list("12345"))
    assert [x["answer"] for x in result] == ["ok", None, None, None, None]
    assert result[1]["reason"] == "validator error"
    assert (
        harm(
            dict(verifier="pickup"),
            dict(
                flags=[False] * 5, outputs=[None, "ask", "book B", "drop A", "invalid"]
            ),
        )
        == 2
    )


def test_pytorch_continual_pause_reload_and_recount(tmp_path):
    pytest.importorskip("torch")
    from test_job50 import trial
    from test_generative import tiny

    model = tiny(tmp_path)
    s = trial().spec
    s["schema"] = "origami.job/2"
    s["settings"].update(mode="benchmark", review_budget=1)
    for j, skill in enumerate(s["skills"]):
        skill["probe"] = [
            dict(group=f"q{j}", cost=1, prompt=f"{21+j} {w} answer", answer=w, change=c)
            for w, c in (("red", "base"), ("blue", "flip"))
        ]
    job = EvolveJob(s)
    path = tmp_path / "job"
    checks = job.run(model, out=path, backend="hf", preflight=True)
    assert checks["required_updates"] == 18 and checks["hidden_width"] > 0
    assert job.run(model, out=path, backend="hf", pause_after=1)["completed"] == 1
    d = job.run(model, out=path, backend="hf")
    assert d == job.verify(path)
    assert job.report(path)["work"]["updates"] == 18
    bad = _load(path / "journal.json")
    bad["events"][0]["decisions"]["full"]["spent"] = 500
    _commit(path / "journal.json", bad)
    d["history"] = _key(bad["events"])
    _commit(path / "decision.json", d)
    with pytest.raises(ValueError, match="review"):
        job.verify(path)


def test_pinned_rule_incumbent_veto():
    from origami.evolve.continual import compare_incumbent
    from origami.evolve.episodes import assess

    spec = continual_starter().spec
    skill = spec["skills"][0]
    skill["incumbent"] = {r["prompt"]: r["answer"] for r in skill["test"]}
    cfg = EvolveJob(spec).settings
    perfect = assess(skill, skill["test"], list(skill["incumbent"].values()))
    assert not compare_incumbent(skill, perfect, cfg)["beats_incumbent"]
    skill["incumbent"][skill["test"][0]["prompt"]] = None
    assert compare_incumbent(skill, perfect, cfg)["beats_incumbent"]
    skill["incumbent"].popitem()
    with pytest.raises(ValueError, match="incumbent"):
        EvolveJob(spec)


def test_workbench_summarizes_continual_task(tmp_path):
    import re
    import threading
    from http.client import HTTPConnection
    from origami.workbench.jobs import server

    try:
        app = server(continual_starter(), "unused", tmp_path)
    except PermissionError:
        pytest.skip("Loopback unavailable")
    with app:
        t = threading.Thread(target=app.serve_forever, daemon=True)
        t.start()
        try:
            port = app.server_port
            c = HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/")
            html = c.getresponse().read().decode()
            assert "What changed the decision?" in html and 'data-op="archive"' in html
            token = re.search("'X-Job':'(.*?)'", html).group(1)
            c.request(
                "POST",
                "/command",
                json.dumps({"op": "status"}),
                headers={
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                    "X-Job": token,
                },
            )
            data = json.loads(c.getresponse().read())
            assert data["job"]["settings"]["review_budget"] == 2
            c.close()
        finally:
            app.shutdown()
            t.join()


def test_cross_job_overlap_and_incompatible_history(tmp_path):
    from origami.evolve.continual import inherit

    j = continual_starter()
    binding = {"base": "example", "backend": "mlx"}
    h = dict(
        binding,
        schema="origami.history/1",
        events=[],
        seen=sorted(identifiers(j.spec)),
        rank=8,
        depth=4,
        tokens=12,
        stop="line",
    )
    f = tmp_path / "history.json"
    _commit(f, h)
    with pytest.raises(ValueError, match="Repeated"):
        inherit(tmp_path, j, binding, tmp_path, True)
    h.update(seen=[], tokens=24)
    _commit(f, h)
    with pytest.raises(ValueError, match="Incompatible"):
        inherit(tmp_path, j, binding, tmp_path, True)
    h.update(tokens=12)
    _commit(f, h)
    with pytest.raises(ValueError, match="Invalid parent"):
        inherit(tmp_path, j, binding, tmp_path, True)


def test_guarded_composition_and_wrong_route():
    # A verified extraction is an input to a second skill. A bad intermediate
    # or a misrouted second action must never become a usable answer.
    def stub(route, prompts):
        return {"extract": ["A"], "dispatch": ["book A"], "mistake": ["book B"]}[route]

    check = guard(
        stub,
        lambda name, p, y: (name == "extract" and y == "A")
        or (name == "dispatch" and y == "book A" and p == "book for A"),
    )
    first = check("extract", ["primary field"])[0]
    request = "book for " + first["answer"]
    assert check("dispatch", [request])[0]["answer"] == "book A"
    assert check("mistake", [request])[0]["action"] == "review"


def test_selectable_strategies_use_their_own_history():
    s = continual_starter().spec
    h = [
        dict(
            name=n,
            axes=[x],
            arms={"full": dict(effective_norm=0.1, dev=dict(correct=4, n=4, both=2))},
        )
        for n, x in zip(["old", "new"], [[1, 0], [0, 1]])
    ]
    for strategy, label in [
        ("geometry", "old"),
        ("recent", "new"),
        ("reset", None),
        ("anchor", "old"),
        ("replay", "old"),
    ]:
        s["settings"]["inheritance"] = strategy
        p = parent(h, [[1, 0]], "full", 0, EvolveJob(s).settings)
        assert (p and p["name"]) == label
    s["settings"]["inheritance"] = "shuffled"
    with pytest.raises(ValueError):
        EvolveJob(s)
