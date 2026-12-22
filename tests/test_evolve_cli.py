"""Offline public workflows. No Hub, writable home folder or pretrained weights needed."""

import json
import sys
from types import SimpleNamespace

import pytest

from origami.cli import main
from origami.evolve import prepare, starter, save_lesson, from_source, validate


def records(n=64):
    return [
        dict(query=f"Which item is this? Index {i}.", label=i % 2, group=i // 2)
        for i in range(n)
    ]


def options():
    return dict(prompt="query", answer="label", labels=["negative", "positive"])


def test_offline_demo_and_complete_fixture(tmp_path, capsys):
    assert main(["evolve", "demo"]) == 0
    output = capsys.readouterr().out
    assert (
        "Export blocked" in output
        and "Export passed" in output
        and "Forced on" in output
    )
    dest = tmp_path / "lesson.json"
    assert main(["evolve", "init", str(dest)]) == 0
    lesson = json.loads(dest.read_text())
    assert lesson == starter()
    assert validate(lesson)["test.target"] == 128
    dest.write_text("keep me")
    assert main(["evolve", "init", str(dest)]) == 1
    assert dest.read_text() == "keep me"


def test_grouped_and_independent():
    d = prepare(iter(records()), pair="group", **options())
    assert d == prepare(records(), pair="group", **options())
    assert d["settings"]["min_pairs"] == 0.7
    all_rows = [d[k] for k in ("discover", "lessons", "calibration")] + [
        d[k]["target"] for k in ("test", "validation")
    ]
    assert sum(map(len, all_rows)) == 64
    assert sum(len({x["pair"] for x in group}) for group in all_rows) == 32
    for group in all_rows:
        for a, b in zip(group[::2], group[1::2]):
            assert a["pair"] == b["pair"] and a["answer"] != b["answer"]
    d = prepare(records(), **options())
    assert d["settings"]["min_pairs"] == 0
    assert all("pair" not in row for row in d["test"]["target"])
    assert d["test"]["ticket"] == starter()["test"]["ticket"]
    assert prepare(records(), **options(), limit=48)["discover"]


def test_split_boundary_and_bad_labels():
    with pytest.raises(ValueError, match="complete"):
        prepare(records(), pair="group", limit=49, **options())
    with pytest.raises(ValueError, match="at least 48"):
        prepare(records(47), **options())
    for v in (-1, 2, False, None):
        rows = records()
        rows[1]["label"] = v
        with pytest.raises(ValueError, match="Unmapped"):
            prepare(rows, **options())
    rows = records()
    rows[17]["query"] = "  " + rows[1]["query"].upper()
    with pytest.raises(ValueError, match="overlapping"):
        prepare(rows, **options())
    d = starter()
    d["test"]["coding"][0]["prompt"] = d["discover"][0]["prompt"]
    with pytest.raises(ValueError, match="overlapping"):
        validate(d)


def test_json_lines_and_template(tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text("".join(json.dumps(x) + "\n" for x in records()))
    dest = tmp_path / "lesson.json"
    assert (
        main(
            [
                "evolve",
                "prepare",
                str(src),
                "--prompt",
                "query",
                "--answer",
                "label",
                "--labels",
                "negative",
                "positive",
                "--template",
                r"Review: {text}\nSentiment:",
                "--out",
                str(dest),
            ]
        )
        == 0
    )
    d = json.loads(dest.read_text())
    assert d["discover"][0]["prompt"].endswith("\nSentiment:")
    with pytest.raises(FileExistsError):
        save_lesson(d, dest)


def test_hub_is_opt_in_and_bounded(monkeypatch):
    called = []

    def fake(repo, **kw):
        called.append((repo, kw))

        def source():
            yield from records()
            raise AssertionError("Read past the limit")

        return source()

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake))
    with pytest.raises(ValueError, match="download"):
        from_source("hf://example/corpus", **options())
    assert not called
    d = from_source(
        "hf://example/corpus",
        download=True,
        subset="english",
        revision="v1",
        limit=64,
        **options(),
    )
    assert called == [
        (
            "example/corpus",
            dict(name="english", revision="v1", split="train", streaming=True),
        )
    ]
    assert d == prepare(records(), **options())


def test_standalone_local_view():
    from origami.workbench.app import page

    marker = "</script><img id='unsafe'>"
    html = page(evolve_report={"test": marker})
    assert marker not in html and "localEvolution" in html


def test_unpaired_lesson_uses_independent_supervision(tmp_path, monkeypatch):
    from dataclasses import replace
    from test_evolve import make_model, fixture_training
    from test_generative import rows
    from origami import Evolve

    path, cfg = make_model(tmp_path)
    with Evolve(
        path, config=replace(cfg, min_pairs=0, candidates=0), device="cpu"
    ) as model:
        args = fixture_training(model, monkeypatch)
        args["verify"] = lambda q, x: True
        examples = [dict(prompt=r["prompt"], answer=r["answer"]) for r in rows(20)]
        res = model.fit(**args, lessons=examples)
        assert res["lesson_pairs"] == 0 and res["lesson_examples"] == 4
        assert res["work"]["updates"] == 2 and res["work"]["candidates"] == 0
