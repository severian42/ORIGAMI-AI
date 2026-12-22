"""Evolve rehearsal controls with no network, plus one tiny real LoRA update."""

from copy import deepcopy
from dataclasses import replace
from importlib.resources import files
import json
import random
import shutil
import subprocess

import pytest

from origami import Evolve, EvolveConfig
from origami.evolve import validate_report
from origami.evolve.rehearsal import Rehearsal, verified_pairs, check_inputs


def pair(i):
    return [([i, t, 9], [t, 1], str(t), None) for t in (3, 4)]


def fixtures(n):
    lessons = [pair(i) for i in range(8)]
    archive = {
        100 + 2 * i + j: (row, j == 1)
        for i in range(n)
        for j, row in enumerate(pair(10 + i))
    }
    return lessons, archive


def test_complete_verified_pairs_only():
    lessons, a = fixtures(2)
    a[1000] = (pair(50)[0], True)
    assert verified_pairs(a, lessons, None) == [(100, 101), (102, 103)]
    # Shuffling IDs or row order does not teach the relation.
    assert verified_pairs(dict(reversed(list(a.items()))), lessons, None) == [
        (102, 103),
        (100, 101),
    ]
    a[101] = (pair(10)[0], False)
    assert verified_pairs(a, lessons, None) == [(102, 103)]
    b = {0: (pair(10)[0], True), 1: (pair(99)[1], False)}
    assert not verified_pairs(b, lessons, None)
    assert verified_pairs(b, lessons, ["g", "g"]) == [(0, 1)]
    assert not verified_pairs(b, lessons, ["g", "h"])
    b[1] = (pair(99)[0], False)
    assert not verified_pairs(b, lessons, ["g", "g"])


def test_ambiguous_or_conflicting_edits_are_never_used():
    lessons, a = fixtures(1)
    b = {
        0: (([3, 3], [3, 1], "3", None), True),
        1: (([3, 4], [4, 1], "4", None), True),
        2: (([4, 3], [4, 1], "4", None), True),
    }
    assert not verified_pairs(b, lessons, None)
    lessons.append([pair(12)[0], ([12, 5, 9], [4, 1], "4", None)])
    assert not verified_pairs(a, lessons, None)


@pytest.mark.parametrize("mode", ["paired", "adaptive", "uniform"])
def test_small_archive_and_full_batches(mode):
    cfg = EvolveConfig(rehearsal=mode, steps=24)
    for n in [0, 1, 2, 12]:
        bank, a = fixtures(n)
        sampler = Rehearsal(cfg, a, bank, None, random.Random(42))
        seen = []
        for _ in range(cfg.steps):
            rows, count = sampler.draw()
            assert len(rows) == 8 and 2 <= count <= 4
            keys = [tuple(row[0]) for row in rows]
            assert len(set(keys)) == 8
            for i in range(count):
                x, y = rows[2 * i : 2 * i + 2]
                assert x[0][0] == y[0][0] and x[2] != y[2]
            seen.extend(k for k in keys if k[0] >= 10)
        d = sampler.report()
        assert d["archive_rows"] == len(seen) == 192 - d["lesson_rows"]
        assert d["peak_reuse"] == max([seen.count(k) for k in seen], default=0)
        if mode == "adaptive" and n == 1:
            assert d["peak_reuse"] == 3
    # One verified row has no verified opposite. All capacity reverts to teaching pairs.
    sampler = Rehearsal(cfg, {100: a[100]}, bank, None, random.Random(42))
    assert sampler.draw()[1] == 4


def test_feedback_uses_both_margins_and_anchor_pressure():
    torch = pytest.importorskip("torch")
    cfg = EvolveConfig(rehearsal="adaptive", steps=12)
    bank, a = fixtures(8)

    def trace(drift):
        s = Rehearsal(cfg, a, bank, None, random.Random(3))
        for i in range(cfg.steps):
            rows, _ = s.draw()
            logits = torch.zeros(8, 2, 6)
            logits[::2, 0, 3] = 5
            logits[1::2, 0, 4] = 5
            logits[1, 0, 4] = -1
            s.observe(logits, rows, drift)
            assert s.priority[s.keys[0]] > s.priority[s.keys[1]]
        return s.report()

    calm, drift = trace(0), trace(4)
    assert drift["returned_pairs"] > calm["returned_pairs"] == 0
    assert drift["weak_pairs"] == cfg.steps and drift["observed_pairs"] == 48
    assert drift["archive_rows"] < calm["archive_rows"]


def test_config_and_cli():
    from origami.evolve.cli import parser
    from origami.evolve import validate, starter

    for settings in [
        dict(project=1),
        dict(rehearsal="typo"),
        dict(rehearsal="paired", batch=2),
    ]:
        with pytest.raises(ValueError):
            EvolveConfig(**settings)
    cfg = EvolveConfig(rehearsal="adaptive")
    for groups in (["solo"], [1, 1], ["a", "b"], ["", ""]):
        with pytest.raises(ValueError):
            check_inputs(cfg, [{"pair": "x"}], ["p", "q"], groups)
    with pytest.raises(ValueError):
        check_inputs(cfg, None, ["x"], None)
    lesson = starter()
    lesson["settings"]["rehearsal"] = "adaptive"
    validate(lesson)
    lesson["lessons"][0].pop("pair")
    with pytest.raises(ValueError):
        validate(lesson)
    args = parser().parse_args(
        ["run", "--model", "local", "--project", "--rehearsal", "adaptive"]
    )
    assert args.project and args.rehearsal == "adaptive"


def test_project_and_report(tmp_path, monkeypatch):
    from test_evolve import make_model, fixture_training
    from test_generative import rows
    from origami.evolve import load_verified

    path, cfg = make_model(tmp_path)
    cfg = replace(
        cfg,
        batch=4,
        project=True,
        max_relative=1.0e-6,
        candidates=0,
        rehearsal="adaptive",
    )
    with Evolve(path, config=cfg, device="cpu") as model:
        job = fixture_training(model, monkeypatch)
        job.update(
            lessons=rows(20), verify=lambda q, a: True, discovery_pairs=["p", "p"]
        )
        model.fit(**job)
        report = model.audit(dict(target=rows(28), old=rows(32)))
        rnd = report["rounds"][0]
        assert rnd["proposed_relative"] > cfg.max_relative
        assert rnd["relative"] == pytest.approx(0.99 * cfg.max_relative, rel=1.0e-4)
        assert rnd["training"]["rehearsal"]["lesson_rows"] == 4
        validate_report(report)
        fold = model.export(tmp_path / "probe.safetensors")
        fp = model.save_report(tmp_path / "audit.json")
    with load_verified(path, fold, fp, device="cpu") as live:
        assert live.fold.relative() <= cfg.max_relative
    invalid = []
    for name, value in [
        ("archive_rows", 2),
        ("distinct_rows", 1),
        ("peak_reuse", 1),
        ("retry_rows", 1),
        ("weak_pairs", 3),
        ("eligible_pairs", 1),
        ("returned_pairs", 2),
        ("pairing", "guess"),
    ]:
        x = deepcopy(report)
        x["rounds"][0]["training"]["rehearsal"][name] = value
        invalid.append(x)
    for name in ["relative", "proposed_relative"]:
        x = deepcopy(report)
        x["rounds"][0][name] = 0
        invalid.append(x)
    for x in invalid:
        with pytest.raises(ValueError):
            validate_report(x)
    if shutil.which("node"):
        check = (
            files("origami.workbench")
            .joinpath("evolve.js")
            .read_text()
            .split("function openEvolution()")[0]
        )
        check += """const cases=JSON.parse(require("fs").readFileSync(0,"utf8"));console.log(JSON.stringify(cases.map(d=>{try{validateEvolution(d);return true;}catch{return false;}})))"""
        data = json.dumps([report] + invalid).encode()
        assert json.loads(
            subprocess.check_output(["node", "-e", check], input=data, timeout=15)
        ) == [True] + [False] * len(invalid)


def test_step_projection_before_next_gradient_and_on_reload(tmp_path, monkeypatch):
    from test_evolve import make_model, fixture_training
    from test_generative import rows
    from origami.evolve import load_verified
    from origami.evolve.cli import parser

    args = parser().parse_args(
        ["run", "--step-projection", "--lr", "0.001", "--model", "local"]
    )
    assert args.step_projection and args.lr == 0.001
    for extra in [dict(project=True, step_projection=True), dict(step_projection=1)]:
        with pytest.raises(ValueError):
            EvolveConfig(**extra)
    path, cfg = make_model(tmp_path)
    cfg = replace(
        cfg, steps=3, lr=0.001, step_projection=True, candidates=0, max_relative=1e-5
    )
    with Evolve(path, config=cfg, device="cpu") as model:
        job = fixture_training(model, monkeypatch)
        job.update(lessons=rows(20), verify=lambda q, a: True)
        forward = model._forward
        norms = []

        def check(batch):
            norms.append(model.fold.relative())
            return forward(batch)

        monkeypatch.setattr(model, "_forward", check)
        model.fit(**job)
        d = model.audit(dict(target=rows(28), old=rows(32)))
        assert max(norms) <= cfg.max_relative
        assert all(
            r["training"]["projection"]["contractions"] == cfg.steps
            for r in d["rounds"]
        )
        assert d["rounds"][1]["identifier"] == d["rounds"][0]["identifier"]
        validate_report(d)
        fold = model.export(tmp_path / "skill.safetensors")
        fp = model.save_report(tmp_path / "report.json")
    with load_verified(path, fold, fp, device="cpu") as m:
        assert m.fold.relative() <= cfg.max_relative
    for key, value in (("peak", 0), ("contractions", 4), ("contractions", 0)):
        broken = deepcopy(d)
        broken["rounds"][0]["training"]["projection"][key] = value
        with pytest.raises(ValueError):
            validate_report(broken)


def test_pair_feedback_prefers_weaker_direction_only_at_equal_exposure():
    lessons, archive = fixtures(4)
    cfg = EvolveConfig(batch=4, rehearsal="adaptive")
    sampler = Rehearsal(cfg, archive, lessons, None, random.Random(18))
    sampler.priority = {0: 0.1, 1: 0.8, 2: 0.6, 3: 0.9}
    assert sampler._select(range(4), 2) == [3, 1]
    sampler.uses[3] = 1
    assert sampler._select(range(4), 2) == [1, 2]
    # The archive is sparse and unpaired, so no replay of the same retry.
    sparse = {100: archive[100], 102: archive[102]}
    sampler = Rehearsal(cfg, sparse, lessons, None, random.Random(18))
    for _ in range(cfg.steps):
        batch, _ = sampler.draw()
        assert all(r[0][0] < 8 for r in batch)
    assert sampler.report()["archive_rows"] == 0
