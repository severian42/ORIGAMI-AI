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
                c.request(method, path, "{}", headers)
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
