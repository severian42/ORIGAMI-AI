"""Unit checks and offline decoder fixtures for verified adapter training."""

from dataclasses import replace
import numpy as np
import pytest
from origami import Evolve, EvolveConfig
from origami.evolve.traces import numeric_answer, repeated, Prism
from origami.learning.preservation import inverse_head, Preservation
from origami.learning.invariant import local_system


def test_filters_and_limits():
    for k, v in [
        ("seed", True),
        ("rank", -1),
        ("rounds", 33),
        ("lr", float("nan")),
        ("frontier", float("inf")),
        ("stop", "auto"),
        ("candidates", -1),
    ]:
        with pytest.raises(ValueError):
            EvolveConfig(**{k: v})
    assert repeated("return test return test " * 6)
    assert not repeated("return x * x * x")
    assert numeric_answer("some work\n#### 1,000") == 1000
    assert numeric_answer("#### 1001") != 1000
    assert numeric_answer(r"\boxed{-2.5}") == -2.5
    for x in [
        "the result is 4",
        "10\n10",
        "#### 8\n#### 9",
        "answer: NaN",
        "1,00",
        "",
        r"\boxed{2",
    ]:
        assert numeric_answer(x) is None
    h = np.random.default_rng(1).normal(size=(30, 7))
    prism = Prism(h, 13)
    np.testing.assert_allclose(prism.score(h), prism.score(h * 2))
    with pytest.raises(FloatingPointError):
        prism.score(h * np.nan)


def test_invariant_repair_and_control():
    Preservation("invariant")
    h = np.array([[1.0, 1], [0.8, 1], [-1, 0], [1, 1]])
    args = (
        h,
        [1, 0, 2, 1],
        [0, 2, 1, 0],
        np.array([0]),
        [0.1],
        ["a", "a", "b", "a"],
        [1] * 4,
    )
    a = local_system(*args)
    assert len(a[0]) == 2
    _, d = inverse_head(*a, 1)
    _, naive = inverse_head(h[:1], [1], [0], [0.1], 1)
    effect = h @ (d[1] - d[0])
    assert abs(effect[1]) < 0.002 and effect[0] > 0.098 and effect[0] == effect[3]
    assert h[1] @ (naive[1] - naive[0]) > 0.08
    views = np.stack([np.array([1.0, j]) for j in range(9)])
    args = views, [1] + [0] * 8, [0] + [1] * 8, np.array([0]), [0.1], ["a"] * 9, [1] * 9
    assert local_system(*args)[0][1, 1] == 1
    assert local_system(*args, placebo=True)[0][1, 1] == 8


def test_paired_drift_senses_common_and_opposite_errors():
    t = pytest.importorskip("torch")
    from origami.evolve.engine import paired_drift

    z = t.zeros((2, 1, 2))
    d = z.clone().requires_grad_()
    loss = paired_drift(d, z, 0, 0, 1)
    assert loss.item() == 0
    a = z.clone()
    a[:, 0, 0] = 1
    assert paired_drift(a, z, 0, 0, 1) == 0.25
    a[1, 0, 0] = -1
    v = paired_drift(a + d, z, 0, 0, 1)
    assert v == 1
    v.backward()
    assert d.grad[0, 0, 0] > 0 > d.grad[1, 0, 0]


def make_model(tmp_path):
    from test_generative import tiny

    return tiny(tmp_path), EvolveConfig(
        rounds=2, steps=1, rank=2, depth=1, tokens=6, batch=2, stop="eos", candidates=2
    )


def test_portable_absolute_weights(tmp_path):
    path, cfg = make_model(tmp_path)
    import torch
    from safetensors.torch import save_file

    fold = tmp_path / "new.safetensors"
    x = torch.tensor([[2, 3, 4]])
    with Evolve(path, config=cfg, device="cpu") as a, torch.no_grad():
        with pytest.raises(RuntimeError):
            a.export(fold)
        a.net.eval()
        first = a.net(x).logits
        for m in a.fold.blocks.values():
            m.B.fill_(0.065)
        changed = a.net(x).logits
        assert not torch.equal(first, changed)
        with a._original():
            assert torch.equal(first, a.net(x).logits)
        dense = (
            sum((2 * m.B @ m.A).norm().item() ** 2 for m in a.fold.blocks.values())
            ** 0.5
            / a.fold.norm
        )
        assert a.fold.relative() == pytest.approx(dense, rel=1e-5)
        a.fold.export(fold)
        with pytest.raises(FileExistsError):
            a.fold.export(fold)
        bad = tmp_path / "bad.safetensors"
        save_file(
            a.fold.snapshot(), bad, metadata=dict(a.fold.meta, identifier="altered")
        )
    with (
        Evolve(path, config=replace(cfg, seed=123), device="cpu") as b,
        torch.no_grad(),
    ):
        with pytest.raises(ValueError, match="checksum"):
            b.mount(bad)
        assert torch.equal(b.net(x).logits, first)
        b.mount(fold)
        assert torch.equal(changed, b.net(x).logits)
        with pytest.raises(RuntimeError):
            b.mount(fold)
    with Evolve(path, config=replace(cfg, tokens=7), device="cpu") as c:
        with pytest.raises(ValueError):
            c.mount(fold)


def fixture_training(m, monkeypatch):
    # Test only. Script candidate generation and the decision outcomes independently of training.
    # The update uses the real transformer, response loss and AdamW.
    from test_generative import rows

    def decode(entries, *, paths, sample=None):
        paths.extend([[2, 1] for _ in entries])
        return ["red"] * len(entries)

    monkeypatch.setattr(m, "_decode", decode)
    monkeypatch.setattr(Prism, "score", lambda self, h: np.zeros(len(h)))
    calls = []

    def measure(panel):
        calls.append(1)
        target_ok = len(calls) in (2, 3, 5)
        return {
            k: [r[2] if k != "target" or target_ok else "miss" for r in rs]
            for k, rs in panel.items()
        }

    monkeypatch.setattr(m, "_measure", measure)
    anchor = rows(0) + rows(4) + rows(8)
    return dict(
        questions=["25", "26"],
        anchors=anchor,
        validation=dict(target=rows(12), old=rows(16)),
        verify=lambda q, a: a == "red",
    )


def test_round_rollback_and_seal(tmp_path, monkeypatch):
    from test_generative import rows

    path, cfg = make_model(tmp_path)
    with Evolve(path, config=replace(cfg, max_ppl=100000), device="cpu") as m:
        args = fixture_training(m, monkeypatch)
        original = m.fold.snapshot()
        r = m.fit(**args)
        assert [s["promoted"] for s in r["rounds"]] == [True, False]
        assert r["work"]["updates"] == 2 and r["work"]["candidates"] == 4
        assert any(not v.equal(original[k]) for k, v in m.fold.snapshot().items())
        assert m.audit(dict(target=rows(28), old=rows(32)))["accepted"]
        m.export(tmp_path / "a.safetensors")
        from origami.evolve import load_verified
        import json

        report = m.save_report(tmp_path / "report.json")
        with load_verified(
            path, tmp_path / "a.safetensors", report, device="cpu"
        ) as kept:
            assert kept.fold.identifier() == m.fold.identifier()
        data = m.report()
        data["audit"]["old"]["lost"] = 1
        report.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Inconsistent"):
            load_verified(path, tmp_path / "a.safetensors", report, device="cpu")
        next(iter(m.fold.params.values())).data.add_(1.0)
        with pytest.raises(RuntimeError, match="changed"):
            m.export(tmp_path / "mutated.safetensors")
        with pytest.raises(RuntimeError):
            m.audit({})
        with pytest.raises(RuntimeError):
            m.fit(**args)


def test_split_and_exception_safety(tmp_path, monkeypatch):
    path, cfg = make_model(tmp_path)
    with Evolve(path, config=cfg, device="cpu") as m:
        args = fixture_training(m, monkeypatch)
        with pytest.raises(ValueError, match="overlapping"):
            m.fit(**args, calibration=list(args["anchors"]))
    with Evolve(path, config=replace(cfg, max_ppl=100000), device="cpu") as m:
        args = fixture_training(m, monkeypatch)
        original = m.fold.snapshot()

        def fail(*args):
            next(iter(m.fold.params.values())).data.fill_(2)
            raise ArithmeticError

        monkeypatch.setattr(m, "_learn", fail)
        with pytest.raises(ArithmeticError):
            m.fit(**args)
        assert all(v.equal(original[k]) for k, v in m.fold.snapshot().items())
        with pytest.raises(RuntimeError):
            m.export(tmp_path / "fail.safetensors")


def test_switch_matches_two_interventions_and_portable_scope(tmp_path):
    from origami.evolve.scope import fit_scope

    path, cfg = make_model(tmp_path)
    import torch

    cfg = replace(cfg, scoped=True)
    fold = tmp_path / "switch.safetensors"
    with Evolve(path, config=cfg, device="cpu") as m, torch.no_grad():
        rows = m._prompts(["red", "blue"], set())
        x = torch.tensor([[2], [3]])
        features = m._features(rows)
        with pytest.raises(ValueError):
            fit_scope(np.repeat(features[:1], 2, axis=0), 1)
        m.fold.scope.copy_(torch.tensor(fit_scope(features, 1)))
        m._use_scope = True
        for mod in m.fold.blocks.values():
            mod.B.fill_(0.1)
        with m._original():
            base = m.net(x).logits
        forced = m.net(x).logits
        with m._route(rows):
            routed = m.net(x).logits
        assert not torch.equal(base, forced)
        assert torch.equal(routed[0], forced[0]) and torch.equal(routed[1], base[1])
        assert all(b.gate is None for b in m.fold.blocks.values())
        m.fold.export(fold)
    with Evolve(path, config=replace(cfg, seed=500), device="cpu") as m:
        m.mount(fold)
        assert m.route(["red", "blue"]) == [True, False]
        with m._route(rows):
            assert torch.equal(routed, m.net(x).logits)


def test_workbench_evolution_record():
    from origami.workbench.app import page
    from importlib.resources import files
    import json
    from origami.evolve.engine import release_reasons

    d = json.loads(files("origami.workbench").joinpath("evolve.json").read_text())
    assert 'id="evoReset"' in page() and d["schema"] == "origami.evolve.v1"
    assert not set(d) & {"prompts", "before", "after", "profile", "answers"}
    assert release_reasons(d["audit"], EvolveConfig(**d["settings"])) == d["reasons"]
    assert not d["accepted"] and d["audit"]["target"]["correct"] == 65
    assert d["audit"]["knowledge"]["lost"] == 1
    assert (
        sum(r["search"]["counts"]["generated"] for r in d["rounds"])
        == d["work"]["candidates"]
    )
    assert d["forced"]["reasoning"]["lost"] == 4


def test_explicit_paired_lessons(tmp_path, monkeypatch):
    from test_generative import rows

    path, cfg = make_model(tmp_path)
    cfg = replace(cfg, candidates=0)
    with Evolve(path, config=cfg, device="cpu") as m:
        with pytest.raises(ValueError, match="Supply verified"):
            m.fit(**fixture_training(m, monkeypatch))
    with Evolve(path, config=cfg, device="cpu") as m:
        args = fixture_training(m, monkeypatch)
        with pytest.raises(ValueError, match="rejected"):
            m.fit(**args, lessons=rows(20))
    with Evolve(path, config=cfg, device="cpu") as m:
        args = fixture_training(m, monkeypatch)
        args["verify"] = lambda p, a: a in ["answer red", "answer blue"]
        out = m.fit(**args, lessons=rows(20))
        assert out["lesson_pairs"] == 2 and out["work"]["updates"] == 2
        assert out["work"]["candidates"] == 0
        assert out["rounds"][0]["search"]["archive"] == 0
        assert out["rounds"][0]["candidate"]["target"]["both"] == 2


def test_no_passing_on_missing_coverage():
    from origami.evolve.engine import release_reasons

    t = dict(correct=8, n=10, initial=2, pairs=0, both=0)
    old = dict(initial=0, lost=0)
    d = {"target": t, "reading": old}
    assert release_reasons(d, EvolveConfig()) == [
        "missing target pairs",
        "no baseline for reading",
    ]
    old.update(initial=3, lost=1)
    assert release_reasons(d, EvolveConfig(min_pairs=0)) == ["lost answers on reading"]


def test_release_and_attribution_are_different():
    import json
    from importlib.resources import files
    from origami.evolve.engine import release_reasons

    data = json.loads(files("origami.workbench").joinpath("alerts.json").read_text())
    cfg = EvolveConfig(**data["settings"])
    assert data["accepted"] and not release_reasons(data["audit"], cfg)
    assert data["audit"]["target"]["both"] == 64
    assert data["audit"]["ticket"]["initial_pairs"] == 24
    assert len(release_reasons(data["forced"], cfg)) == 3


def test_recorded_studies():
    from pathlib import Path
    import json
    from origami.evolve.engine import release_reasons

    b = Path(__file__).resolve().parents[1] / "benchmarks"
    runs = json.loads((b / "evolve.json").read_text())["runs"]
    assert len(runs) == 15 and sum(r["accepted"] for r in runs) == 7
    for r in runs:
        assert r["work"]["candidates"] == sum(
            q["counts"]["generated"] for q in r["rounds"]
        )
        assert r["reasons"] == release_reasons(
            r["audit"], EvolveConfig(**r["settings"])
        )
        if r["accepted"]:
            assert r["verification"]["reproduced"] == 272
            assert not r["reasons"]
        else:
            assert r["reasons"]
    d = json.loads((b / "invariant.json").read_text())
    for a in d["models"].values():
        assert len(a["methods"]) == 4
        for m in a["methods"].values():
            assert len(m["runs"]) == 2
            for r in m["runs"]:
                assert r["other_lost"] == sum(
                    x["lost"] for k, x in r["stats"].items() if k != "target"
                )
                assert sum(r["check"]["actions"].values()) == 32
