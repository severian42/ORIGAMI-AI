"""Regression tests for the local sequence protocol, with no network downloads."""

import copy
import json
from pathlib import Path
import pytest

from origami import EvolveJob
from origami.evolve.job_cli import starter, main
from origami.evolve.verification import equivalent
from origami.evolve.episodes import history_choice
from origami.evolve.job import _commit, _load


@pytest.mark.parametrize(
    "kind,a,b,bad",
    [
        ("exact", "a", "a ", "A"),
        ("number", "1.00", "1", "1.001"),
        (
            "json",
            '{"ok":true,"n":2}',
            '{"n":2,"ok":true}',
            '{"ok":false,"ok":true,"n":2}',
        ),
        (
            "pickup",
            "book A;drop B",
            "cancel B;schedule A",
            "cancel B;schedule A;move C",
        ),
        ("pickup", "ask", "ask", "wait"),
        ("pickup", "book A", "schedule A", "drop A;book A"),
        ("program", "double inc", "neg neg double inc", "inc double"),
        ("program", "double", "double", "import os"),
    ],
)
def test_checkers(kind, a, b, bad):
    assert equivalent(kind, a, b)
    assert not equivalent(kind, a, bad)
    assert not equivalent(kind, a, None)
    assert not equivalent("json", "1", "NaN")


def test_compile_stream_and_cli(tmp_path, capsys):
    s = starter().spec
    data = [dict(r, skill=None, role="protected") for r in s["protected"]]
    for key in ["teach", "practice", "dev", "test"]:
        data.extend(dict(r, skill="dispatch", role=key) for r in s["skills"][0][key])
    args = dict(kinds={"dispatch": "pickup"}, settings=s["settings"])
    job = EvolveJob.from_rows(iter(data), **args)
    assert job.spec == s
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(map(json.dumps, data)))
    assert EvolveJob.from_jsonl(path, **args).fingerprint == job.fingerprint
    path = tmp_path / "a.json"
    assert main(["init", str(path)]) == 0
    assert main(["init", str(path)]) == 1
    assert main(["inspect", str(path)]) == 0
    assert EvolveJob.from_json(path).inspect() == job.inspect()
    assert main(["status", str(path), "--out", str(tmp_path)]) == 0
    with pytest.raises(ValueError):
        EvolveJob.from_rows(data[:-1], **args)
    with pytest.raises(ValueError):
        EvolveJob.from_rows(data + data, **args)
    with pytest.raises(ValueError):
        EvolveJob(s, verifiers={"dispatch": lambda p, x: True})


@pytest.mark.parametrize(
    "change", ["prompt", "group", "answer", "deps", "size", "kind"]
)
def test_boundaries(change):
    spec = starter().spec
    skill = spec["skills"][0]
    if change == "deps":
        skill["depends"] = ["dispatch"]
    elif change == "size":
        spec["settings"]["tokens"] = 513
    elif change == "kind":
        skill["verifier"] = "shell"
    elif change == "answer":
        skill["test"][0]["answer"] = skill["test"][1]["answer"]
    else:
        skill["test"][0][change] = skill["teach"][0][change]
    with pytest.raises(ValueError):
        EvolveJob(spec)


def test_priors():
    assert history_choice([])[0] == "recursive"
    rows = [
        dict(arms={"contrast": dict(rounds=[dict(kept=dict(correct=2, both=1, n=2))])})
    ]
    assert history_choice(rows)[0] == "contrast"


def trial():
    def group(i):
        return [
            dict(group=str(i), prompt=f"{i} {c} answer", answer=c)
            for c in ("red", "blue")
        ]

    def skill(i):
        return dict(
            name=f"route{i}",
            verifier="exact",
            teach=group(i) + group(i + 1),
            practice=group(i + 2),
            dev=group(i + 3),
            test=group(i + 4),
        )

    return EvolveJob(
        dict(
            schema="origami.job/1",
            skills=[skill(0), skill(5)],
            protected=group(44),
            settings=dict(
                mode="study",
                tokens=4,
                batch=4,
                rank=2,
                depth=1,
                rounds=1,
                steps=1,
                stop="eos",
                context=128,
            ),
        )
    )


def test_torch_real_step_recovery_and_tamper(tmp_path):
    pytest.importorskip("torch")
    from test_generative import tiny

    model = tiny(tmp_path)
    j = trial()
    root = tmp_path / "resumed"
    assert j.run(model, backend="hf", out=root, preflight=True)["rows"] == 22
    assert j.run(model, backend="hf", out=root, pause_after=1)["status"] == "paused"
    assert j.status(root)["completed"] == 1
    resumed = j.run(model, backend="hf", out=root)
    direct = j.run(model, backend="hf", out=tmp_path / "direct")
    assert j.verify(root) == resumed
    assert resumed["released"] == direct["released"]
    assert [x["arms"] for x in resumed["skills"]] == [
        x["arms"] for x in direct["skills"]
    ]
    assert j.status(root)["work"]["updates"] >= 10
    assert resumed["status"] == "blocked"
    with pytest.raises(ValueError):
        j.export(root, tmp_path / "bundle")
    with j.serve(model, root) as ask:
        with pytest.raises(ValueError):
            ask("route0", ["0 red answer"])
    decision = _load(root / "decision.json")
    decision["skills"][0]["arms"]["preserve"]["correct"] = 99
    _commit(root / "decision.json", decision)
    with pytest.raises(ValueError):
        j.verify(root)
    adapter = next((tmp_path / "direct" / "branches").glob("*.safetensors"))
    adapter.write_bytes(b"x")
    with pytest.raises(ValueError, match="Changed branch"):
        j.verify(tmp_path / "direct")


def test_budget_and_seal(tmp_path):
    pytest.importorskip("torch")
    from test_generative import tiny

    model = tiny(tmp_path)
    spec = trial().spec
    spec["settings"]["max_updates"] = 0
    j = EvolveJob(spec)
    root = tmp_path / "refusal"
    with pytest.raises(TimeoutError):
        j.run(model, out=root, backend="hf")
    assert j.status(root)["work"]["updates"] == 0
    journal = _load(root / "journal.json")
    journal["phase"] = "auditing"
    _commit(root / "journal.json", journal)
    with pytest.raises(RuntimeError, match="Interrupted"):
        j.run(model, out=root, backend="hf")


def test_dependency_isolation_and_export(tmp_path, monkeypatch):
    spec = starter().spec
    for key in ["b", "c", "d"]:
        s = copy.deepcopy(spec["skills"][0])
        s["name"] = key
        if key == "d":
            s["depends"] = ["b"]
        for role in ("teach", "practice", "dev", "test"):
            for r in s[role]:
                r.update(prompt=key + r["prompt"], group=key + r["group"])
        spec["skills"].append(s)
    j = EvolveJob(spec)
    monkeypatch.setattr(
        j,
        "verify",
        lambda out: dict(released={s["name"]: "prompt" for s in spec["skills"]}),
    )
    assert j.route(tmp_path, "b", enabled=False) == ["b", "d"]
    with pytest.raises(ValueError, match="dependencies"):
        j.route(tmp_path, "d", enabled=True)
    assert j.route(tmp_path, "b", enabled=True) == ["d"]
    assert j.route(tmp_path, "d", enabled=True) == []


def test_job_workbench(tmp_path):
    from origami.workbench.jobs import server
    from http.client import HTTPConnection
    import re, threading

    try:
        http = server(starter(), "unused", tmp_path)
    except PermissionError:
        pytest.skip("Loopback unavailable")
    with http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            port = http.server_port

            def request(method, url, **kw):
                c = HTTPConnection("127.0.0.1", port, timeout=5)
                c.request(method, url, **kw)
                response = c.getresponse()
                body = response.read().decode()
                c.close()
                return response.status, body

            status, html = request("GET", "/")
            assert status == 200 and "Teach one skill" in html
            assert request("GET", "/", headers={"Host": "example.com"})[0] == 403
            token = re.search("'X-Job':'(.*?)'", html).group(1)
            headers = {
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{port}",
                "X-Job": token,
            }
            assert request("POST", "/command", body='{"op":"run"}')[0] == 403
            assert (
                request(
                    "POST",
                    "/command",
                    headers=dict(headers, Origin="null"),
                    body='{"op":"run"}',
                )[0]
                == 403
            )
            assert (
                request("POST", "/command", headers=headers, body='{"op":"unknown"}')[0]
                == 400
            )
            status, body = request(
                "POST", "/command", headers=headers, body='{"op":"status"}'
            )
            assert status == 200 and json.loads(body)["job"]["phase"] == "new"
        finally:
            http.shutdown()
            thread.join(timeout=2)
