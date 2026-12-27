"""Offline checks of the copyable developer examples and installed Python surface."""

from dataclasses import fields
import json
from pathlib import Path
import re
import runpy
import sys

import origami
from origami import evolve


ROOT = Path(__file__).resolve().parents[1]
GUIDE = "docs/DEVELOPER_GUIDE.md"
EXAMPLE = "examples/generative/custom_evolve.py"


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def blocks(name):
    return re.findall(r"~~~python\n(.*?)\n~~~", read(name), re.DOTALL)


def example(name, contains):
    block, = [s for s in blocks(name) if contains in s]
    return block


def test_public_signatures_and_defaults():
    index = read("docs/SYMBOLS.md")
    for module in (origami, evolve):
        for name in module.__all__:
            assert f"[`{name}`]" in index
    if sys.version_info[:2] == (3, 12):
        assert runpy.run_path(str(ROOT / "tools/api_index.py"))["render"]() == index
    table = read("docs/API.md")
    for field in fields(origami.EvolveConfig):
        row, = [line for line in table.splitlines() if line.startswith(f"| `{field.name}` |")]
        default = row.split("|")[2].strip().strip('`"')
        if isinstance(field.default, float):
            assert float(default) == field.default
        else:
            assert default == str(field.default)


def test_guide_and_script_share_the_training_function():
    code = example(GUIDE, "def train_skill(")
    assert code.split('if __name__')[0].strip() in read(EXAMPLE)
    for doc in (GUIDE, "README.md", "docs/INTEGRATION.md", "docs/BUILDS.md", "docs/API.md"):
        for block in blocks(doc):
            compile(block, doc, "exec")


def test_readme_demo_and_receiver(capsys):
    from origami.cli import main

    expected, = re.findall(r"~~~text\n(.*?)\n~~~", read("README.md"), re.DOTALL)
    assert main(["evolve", "demo"]) == 0
    assert expected in capsys.readouterr().out
    exec(example("docs/INTEGRATION.md", "from origami import EvidenceIntegrator"), {})
    assert "'answer': 'send'" in capsys.readouterr().out


def test_build_lesson_and_verifier(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exec(example("docs/BUILDS.md", "save_lesson(lesson,"), {})
    data = json.loads(read(tmp_path / "builds.json"))
    counts = evolve.validate(data)
    assert [counts[k] for k in ("discover", "lessons", "calibration",
                                "validation.target", "test.target")] == [64, 8, 16, 20, 20]
    checker = runpy.run_path(str(ROOT / EXAMPLE))["exact_verifier"](data)
    for group in ("discover", "lessons"):
        for row in data[group]:
            assert checker(row["prompt"], row["answer"].strip())
            assert not checker(row["prompt"], "wrong")
    for group in ("validation", "test"):
        for row in data[group]["target"]:
            assert not checker(row["prompt"], row["answer"].strip())


def test_protected_panels_and_compiler(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    exec(example(GUIDE, "def ticket_pairs("), {})
    protected = json.loads(read(tmp_path / "protection.json"))
    counts = evolve.validate(protected)
    assert counts["validation.copy_id"] == 16
    assert counts["test.copy_id"] == 32
    capsys.readouterr()
    exec(example(GUIDE, "Compiler.load()"), {})
    assert capsys.readouterr().out.splitlines() == [
        "compiled coin", "compiled key", "abstain None"
    ]


def test_shelf_finder_offline():
    import subprocess

    subprocess.run(
        [sys.executable, "-m", "unittest", "-v", "test_shelf"],
        cwd=ROOT / "examples" / "shelf_finder",
        check=True,
    )


def test_readme_practice_comparison(monkeypatch, capsys):
    """Run the public recount against the tracked alert study."""
    monkeypatch.chdir(ROOT)
    exec(example("README.md", 'Path("benchmarks/evolve.json")'), {})
    rows = {line.split()[0]: line.split()[1:] for line in capsys.readouterr().out.splitlines()}
    expected = {
        "only-42": (115, 51),
        "only-73": (73, 20),
        "invariant-42": (128, 64),
        "invariant-73": (128, 64),
        "replay-42": (128, 64),
        "replay-73": (128, 64),
    }
    assert set(rows) == set(expected)
    for arm, (correct, pairs) in expected.items():
        assert " ".join(rows[arm]) == f"{correct} correct, {pairs} complete pairs, 0 old answers lost"


def test_readme_figures_have_self_contained_mobile_layouts():
    from xml.etree import ElementTree

    figures = re.findall(r"<picture>(.*?)</picture>", read("README.md"), re.S)
    assert figures
    for figure in figures:
        mobile, = re.findall(r'srcset="([^"]+)"', figure)
        wide, = re.findall(r'src="([^"]+)"', figure)
        assert re.search(r'alt="[^"]+"', figure)
        for filename in (mobile, wide):
            svg = ElementTree.fromstring(read(filename))
            assert svg.get("viewBox")
            for tag in ("title", "desc"):
                assert svg.findtext("{http://www.w3.org/2000/svg}" + tag)
            for node in svg.iter():
                assert node.tag.split("}")[-1] not in {"script", "foreignObject"}
                for key, value in node.attrib.items():
                    if key.split("}")[-1] == "href":
                        assert value.startswith("#")
