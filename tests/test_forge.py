import importlib.util
import sys
from pathlib import Path
import shutil

import pytest


@pytest.fixture
def forge(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "examples" / "forge"

    def load(key):
        spec = importlib.util.spec_from_file_location(key, directory / (key + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, key, module)
        spec.loader.exec_module(module)
        return module

    load("course")
    load("audit")
    app = load("assistant")
    app.analysis = load("results")
    return app


def test_inactive_and_missing(forge):
    assert forge.propose(None, [], "diff", "readme.txt", "hide it")["status"] == "defer"
    assert (
        forge.propose(lambda *_: [None], ["diff"], "diff", "a.cfg", "show")["status"]
        == "defer"
    )
    assert len(forge.lesson().spec["skills"]) == 8


@pytest.mark.parametrize(
    "path", [".git", "*.md", "../x", "a/#", "-f", "!unsafe", "a b", "x\n*.txt"]
)
def test_scoped_path(forge, path):
    with pytest.raises(ValueError):
        forge.rule(path, "diff", "set")


@pytest.mark.skipif(not shutil.which("git"), reason="Needs Git")
def test_actual_git(forge):
    for key in forge.RULES:
        for value in forge.STATES:
            assert forge.measure(key, value) == (value, "unspecified")
    got = forge.propose(
        lambda *_: ["unset"], ["diff"], "diff", "notes.md", "hide the patch"
    )
    assert got["line"] == "notes.md -diff"


def test_study_summary_roundtrip(forge):
    import json

    rows = [
        dict(skill=k, arm=a, pairs=int(a == "both"))
        for k in forge.RULES
        for a in ("both", "weights")
    ]
    diff = forge.analysis.compare(rows, "both", "weights")
    report = json.loads(
        json.dumps(dict(diff=diff, useful=diff["points"] >= 5), allow_nan=False)
    )
    assert report["useful"] and report["diff"]["points"] == 12.5
