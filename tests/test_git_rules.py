"""Executable contracts, no GPU and no user repository."""

from pathlib import Path
import runpy
import shutil
import pytest
from origami.evolve import GitVerifier

git = pytest.mark.skipif(shutil.which("git") is None, reason="needs local git")


@git
def test_scope_exceptions_limits_and_alternatives(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / ".gitignore"
    sentinel.write_text("mine\n")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "fake"))
    cases = {
        "q": {
            "one.log": True,
            "lib/two.log": True,
            "read.me": False,
            "old.tmp": True,
            "mine": False,
        },
        "exception": {"out/cache": True, "out/keep.txt": False, "src/out/cache": False},
    }
    v = GitVerifier(cases, existing="*.tmp", limit=9)
    with v:
        assert v("q", "*.log")
        assert v("q", "**/*.log")
        assert not v("q", "/*.log")
        assert not v("q", "*")
        assert not v("q", "```\n*.log\n```")
        assert not v("q", None)
        assert not v("exception", "/out/\n!/out/keep.txt")
        assert v("exception", "/out/*\n!/out/keep.txt")
        assert not v("q", "*.log\n!*.tmp")
        with pytest.raises(RuntimeError, match="budget"):
            v("q", "*.log")
    assert v.calls == 9 and v.passed == 3 and v.executions == 7
    assert sentinel.read_text() == "mine\n"
    with pytest.raises(RuntimeError):
        v("q", "*.log")


@pytest.mark.parametrize(
    "path", ["../x", "a//b", ".git/config", "a/./b", "/file", "a\0b", "x\n", "./.GiT/x"]
)
def test_bad_contract(path):
    with pytest.raises(ValueError):
        GitVerifier({"q": {path: True, "ok": False}})


@git
@pytest.mark.parametrize("varied", [False, True])
def test_lessons_preserve_every_control(varied):
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/git_rules/train.py")
    )
    task, contracts = example["make"](varied)
    lesson = task.lesson()
    with GitVerifier(contracts, existing=example["EXISTING"]) as judge:
        for key in ("lessons", "discover", "calibration", "validation", "test"):
            rows = (
                lesson[key]["target"] if key in ("validation", "test") else lesson[key]
            )
            for r in rows:
                assert judge(r["prompt"], r["answer"])
        assert judge.calls == len(contracts)


@git
def test_directory_must_not_hide_the_homonymous_file():
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/git_rules/train.py")
    )
    for kind in (1, 2):
        paths = example["contract"](kind, "downloads", kind == 1, True)
        with GitVerifier({"q": paths}, existing="*.tmp") as judge:
            assert judge("q", "/downloads/")
            assert not judge("q", "/downloads")
