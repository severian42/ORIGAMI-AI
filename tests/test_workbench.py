"""Offline regression checks for the base wheel, including the actual HTTP boundary."""

from http.client import HTTPConnection
import json
from threading import Thread
from importlib.resources import files

import pytest
from origami import __version__
from origami.workbench.app import Workbench, main, page, validate
from origami.workbench.recipes import MODELS, EXAMPLES


def test_static_export(tmp_path):
    artifact = tmp_path / "local.html"
    assert main(["--export", str(artifact)]) == 0
    html = artifact.read_text(encoding="utf8")
    assert html == page() and __version__ in html
    assert '"token": ""' in html and "WORKBENCH_DATA" not in html
    assert "<script src" not in html and "https://" not in html
    with pytest.raises(SystemExit):
        main(["--export", str(artifact)])


def test_shared_offline_artwork():
    from origami.auditing.view import page as report

    # Both exports must stand alone, including when a prompt resembles markup.
    prompt = "</script><script>alert(1)</script><!--BRAND-->"
    for html in (page(), report({"question": prompt}, None)):
        assert html.count('id="horizon"') == 1
        assert html.count('id="wordmark"') == 1
        assert 'href="#horizon"' in html and 'href="#wordmark"' in html
        assert "<!--BRAND-->" not in html and prompt not in html
        assert "<script src" not in html and "https://" not in html


def test_shipped_observations():
    data = json.loads(
        files("origami.workbench").joinpath("examples.json").read_text("utf-8")
    )
    assert data.keys() == MODELS.keys()
    for model, runs in data.items():
        assert runs.keys() == EXAMPLES.keys()
        for name, run in runs.items():
            inputs = EXAMPLES[name]
            assert validate(dict(model=model, inputs=inputs), None) == (model, inputs)
            if "pairs" in inputs:
                assert len(run["layers"]) == 3
                assert run["work"]["edits"] == 24 and run["work"]["prefills"] == 36
                for trace in run["layers"]:
                    assert trace["strengths"] == [i / 10 for i in range(9)]
                    assert trace["restored"] and len(trace["winners"]) == 9
                    x, y = trace["series"]
                    assert x["id"] != y["id"]
                    assert trace["winners"][0]["id"] == x["id"]
                    for i, winner in enumerate(trace["winners"]):
                        assert 0 <= winner["probability"] <= 1
                        for curve in (x, y):
                            assert 0 <= curve["values"][i] <= winner["probability"]
                            if curve["id"] == winner["id"]:
                                assert curve["values"][i] == winner["probability"]
            else:
                assert run["work"]["prefills"] == 1 and run["work"]["edits"] == 0
                for a in run["answers"].values():
                    if a["text"]:
                        assert inputs["passage"][a["start"] : a["end"]] == a["text"]
    assert [
        l["winners"][5]["token"].strip() for l in data["smol"]["Color shift"]["layers"]
    ] == ["red", "red", "blue"]


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"pairs": [], "prompt": "x"},
        {"pairs": [["x", "x"]], "prompt": "x"},
        {"passage": "x" * 5001, "question": "x"},
        {"passage": "hi", "question": None},
    ],
)
def test_no_arbitrary_inputs(invalid):
    for model, inputs in [
        ("smol", invalid),
        ("custom", EXAMPLES["Color shift"]),
        ("../model", EXAMPLES["Color shift"]),
    ]:
        with pytest.raises(ValueError):
            validate(dict(model=model, inputs=inputs), None)


def test_local_requests(monkeypatch):
    with Workbench() as s:
        assert s.server_address[0] == "127.0.0.1"
        t = Thread(target=s.serve_forever, daemon=True)
        t.start()

        def send(method, path, headers):
            c = HTTPConnection(*s.server_address, timeout=4)
            try:
                # Browser navigation sends no GET body. Unread bytes can cause
                # the socket to reset while the client reads a large response.
                c.request(method, path, "{}" if method == "POST" else None, headers)
                r = c.getresponse()
                return r.status, r.read()
            finally:
                c.close()

        try:
            assert send("GET", "/", {}) == (200, s.html)
            assert send("GET", "/", {"Host": "example.invalid"})[0] == 403
            good = {
                "Origin": s.origin,
                "X-Origami": s.token,
                "Content-Type": "application/json",
            }
            for field in good:
                assert send("POST", "/run", {**good, field: "invalid"})[0] == 403
            assert send("POST", "/run", good)[0] == 400
            monkeypatch.setattr(s.engine, "execute", lambda _: {"ok": True})
            assert send("POST", "/run", good) == (200, b'{"ok": true}')
            assert send("POST", "/unload", good)[0] == 200
        finally:
            s.shutdown()
            t.join()


def test_local_folder_and_bridge(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from origami.workbench.app import Engine

    engine = Engine(str(tmp_path))
    calls = []
    session = SimpleNamespace(
        info=dict(
            backend="unit",
            device="cpu",
            depth=24,
            layers=(6, 12, 18),
            dtype="float32",
            profile="abc",
            sensitive=str(tmp_path),
        )
    )
    bot = SimpleNamespace(session=session, close=lambda: calls.append("closed"))

    def open_model(name, download):
        assert name == str(tmp_path) and not download
        calls.append("loaded")
        return bot

    monkeypatch.setattr("origami.autonomous", open_model)
    monkeypatch.setattr("origami.workbench.app.run", lambda bot, inputs: {})
    for key in ("Color shift", "Boat color"):
        result = engine.execute(dict(model="custom", inputs=EXAMPLES[key]))
        assert result["checkpoint"]["layers"] == (6, 12, 18)
        assert str(tmp_path) not in json.dumps(result)
    engine.close()
    assert calls == ["loaded", "closed"]
    assert "Boat color" in page()
    with pytest.raises(SystemExit):
        main(["--model", str(tmp_path / "missing")])


def test_recorded_refund_story():
    """All headline counts must come from the packaged paired decisions."""
    from origami import AcceptanceSuite

    fixture = json.loads(
        files("origami.workbench").joinpath("refunds.json").read_text("utf-8")
    )
    contract = fixture["contract"]
    AcceptanceSuite(**contract)
    choices = contract["choices"]
    key = {c["id"]: c["expected"] for c in contract["cases"]}
    assert list(fixture["runs"]) == ["smollm2", "qwen2.5"]
    for model, rows in fixture["runs"].items():
        assert [(r["case"], r["order"]) for r in rows] == [
            (case, order) for case in key for order in (choices, choices[::-1])
        ]
        assert sum(r["first"] == key[r["case"]] for r in rows) == 4
        assert all(r["restored"] and r["layer"] > 0 for r in rows)
        assert all(r["reads"] == (6 if r["review"] is None else 8) for r in rows)
        assert all(
            r["answer"] == (r["proposal"] if r["review"] else r["first"]) for r in rows
        )
        if model == "smollm2":
            assert all(r["first"] == r["order"][1] for r in rows)
            assert sum(r["answer"] == key[r["case"]] for r in rows) == 5
            assert rows[-1]["case"] == "other-ticket"
            assert rows[-1]["first"] == rows[-1]["edited"] == "Pending"
            assert rows[-1]["mean"] == rows[-1]["answer"] == "Sent"
            assert rows[-1]["review"] is True
        else:
            assert all(r["first"] == r["answer"] == "Pending" for r in rows)
    assert "Swap order" in page() and 'id="ori"' in page()


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_selected_backend_reaches_custom_workbench_only(monkeypatch, tmp_path, backend):
    from origami.workbench.app import Engine

    seen = []

    def capture(name, **kwargs):
        seen.append((name, kwargs))
        raise RuntimeError("captured")

    monkeypatch.setattr("origami.autonomous", capture)
    model = str(tmp_path)
    for choice in ("custom", next(iter(MODELS))):
        with pytest.raises(RuntimeError, match="captured"):
            Engine(model, backend).execute(
                dict(model=choice, inputs=EXAMPLES["Color shift"])
            )
    assert seen[0] == (model, {"download": False, "backend": backend})
    assert seen[1][1] == {"download": False}
    assert f'"backend": "{backend}"' in page(custom=True, backend=backend)
    with pytest.raises(SystemExit):
        main(["--backend", backend])


@pytest.mark.parametrize(
    "pairs,prompt",
    [([["one", "two"], ["one", "two"]], "three"), ([["one", "two"]], "two")],
)
def test_workbench_requires_new_probe_and_unique_pairs(pairs, prompt):
    with pytest.raises(ValueError, match="Duplicate pair|Probe overlaps"):
        validate(dict(model="smol", inputs=dict(prompt=prompt, pairs=pairs)), None)
