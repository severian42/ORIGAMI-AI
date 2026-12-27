"""NEXUS control plane, audits and file integrity without a GPU."""

import json, struct
import numpy as np
import pytest
from origami import ContinualLearner
from origami.evolve import nexus as nx
from origami.evolve.nexus_export import _region, _replace


def rows(key):
    return [
        dict(prompt=key + " " + str(i), answer=answer)
        for i, answer in enumerate(("one", "two"))
    ]


def test_pairs_and_leakage():
    x = dict(name="first", teach=rows("a"), dev=rows("b"))
    assert len(nx.validate([x])) == 4
    for bad in (
        dict(x, dev=rows(" A ")),
        dict(x, dev=x["dev"][:1]),
        dict(x, test=rows("c")),
        dict(x, name="../../p"),
    ):
        with pytest.raises(ValueError):
            nx.validate([bad])
    x["teach"][1]["answer"] = "one"
    with pytest.raises(ValueError):
        nx.validate([x])


@pytest.mark.parametrize(
    "options,answer",
    [("AA", "A"), ("AB", "AB"), ("AB", "X"), ("ABCDE", "A"), ("B ", "B")],
)
def test_protection(options, answer):
    with pytest.raises(ValueError):
        nx._guards([dict(prompt="Which?", answer=answer, options=options)], set())


def test_preserve_checks_gross_losses_and_bounds():
    improved = nx.change([False, False], [True, False])
    static = nx.change([True, False], [True, False])
    swap = nx.change([True, False], [False, True])
    assert not nx.gate(improved, static, static, 0.18)
    assert "lost earlier example" in nx.gate(improved, swap, static, 0.1)
    assert "lost protection" in nx.gate(improved, static, swap, 0.1)
    assert "norm limit" in nx.gate(improved, static, static, float("nan"))
    assert nx.gate(static, static, static, 0.1)


def test_meta_controller_updates_without_changing_comparator_grid():
    history = [dict(strategies=[dict(recipe=2, trials=[dict(reward=1.0)])])]
    assert nx._choices(history, "nexus")[0] == [2, 0, 3, 6, 4]
    assert nx._choices(history, "projected")[0] == [0, 1, 2]
    assert nx._choices(history, "adaptive")[0] == nx._choices(history, "ablated")[0]
    assert nx._choices(history, "fixed")[0] == [0, 1, 3]


def test_audit_vetoes_transient_forgetting_even_when_recovered():
    good = [
        dict(flags=[False] * 6 + [True, True]),
        dict(flags=[True, True, False, False, False, False, True, True]),
        dict(flags=[True] * 4 + [False, False, True, True]),
        dict(flags=[True] * 8),
    ]
    assert nx._retention(good, [2] * 3)["passed"]
    good[2]["flags"][0] = False
    result = nx._retention(good, [2] * 3)
    assert result["loss_events"] == [0, 1, 0] and not result["passed"]
    good[2]["flags"][0] = True
    good[-1]["flags"][-1] = False
    assert not nx._retention(good, [2] * 3)["passed"]


def test_damaged_record(tmp_path):
    path = tmp_path / "journal.json"
    nx._atomic(path, dict(stage=4))
    assert nx._read(path)["stage"] == 4
    path.write_text(path.read_text().replace('"stage": 4', '"stage": 9'))
    with pytest.raises(ValueError, match="Changed"):
        nx._read(path)


def test_projection_patch_and_refusal(tmp_path):
    source = tmp_path / "old"
    dest = tmp_path / "new"
    replacement = tmp_path / "fresh"
    header = json.dumps(
        {"m": {"shape": [1, 2], "data_offsets": [2, 6], "dtype": "BF16"}}
    ).encode()
    start = struct.pack("<Q", len(header)) + header
    original = start + b"AAxxxxZZ"
    source.write_bytes(original)
    replacement.write_bytes(start + b"EEabcdFF")
    _replace(source, dest, "m", replacement, (1, 2))
    assert source.read_bytes() == original and not dest.samefile(source)
    assert dest.read_bytes() == start + b"AAabcdZZ"
    with pytest.raises(ValueError):
        _replace(source, dest, "m", replacement, (1, 2))
    with pytest.raises(ValueError):
        _region(dest, "m", (2, 1))
    replacement.write_bytes(start + b"xx")
    with pytest.raises(ValueError):
        _region(replacement, "m", (1, 2))


def test_stage_restored_even_on_generation_error():
    class N:
        def set(self, w):
            self.w = w

        def greedy(self, prompts, tokens):
            assert self.w == 0
            raise ValueError("bad prompt")

    engine = ContinualLearner.__new__(ContinualLearner)
    engine._n = N()
    engine._weights = [0, 1]
    with pytest.raises(ValueError):
        engine.generate("x", stage=0)
    assert engine._n.w == 1
    with pytest.raises(ValueError):
        engine.generate("x", stage=-1)
    engine.close()
    with pytest.raises(RuntimeError):
        engine.generate("x")


def test_response_geometry():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(9, 7))
    w, delta = rng.normal(size=(2, 5, 7))
    h = rng.normal(size=(9, 5))
    np.testing.assert_allclose(
        h + x @ (w + delta).T - (h + x @ w.T), x @ delta.T, atol=1e-12
    )
    a, b = rng.normal(size=(2, 5))
    bias = rng.normal(size=5)
    np.testing.assert_allclose((a + bias) - (b + bias), a - b, atol=1e-12)


def test_safe_export_needs_matching_positive_audit(tmp_path):
    engine = ContinualLearner.__new__(ContinualLearner)
    engine.root = tmp_path
    engine.path = tmp_path / "journal.json"
    engine._j = {"history": [{"accepted": True}]}
    nx._atomic(engine.path, engine._j)
    engine._n = object()
    engine._weights = [0, 1]
    with pytest.raises(ValueError, match="Audit this"):
        engine.export(tmp_path / "out")
    nx._atomic(
        tmp_path / "audit-01.json",
        dict(
            journal=nx.digest(engine._j),
            results=dict(sizes=[2], passed=True),
            trials=[
                dict(flags=[True, False, True, False]),
                dict(flags=[False, True, False, False]),
            ],
        ),
    )
    with pytest.raises(ValueError, match="verification failed"):
        engine.export(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_requires_minimum_paired_evidence_per_lesson():
    # Aggregate and protection are both good. The learner never solved lesson two.
    trial = [
        {"flags": [False] * 4 + [True, True]},
        {"flags": [True, True, False, False, True, True]},
        {"flags": [True, True, True, False, True, True]},
    ]
    outcome = nx._retention(trial, [2, 2])
    assert outcome["final"]["gain"] == 3 and not outcome["passed"]
    assert [v["gain"] for v in outcome["complete_pairs"]] == [1, 0]
    trial[-1]["flags"][3] = True
    assert nx._retention(trial, [2, 2])["passed"]


def test_transient_base_loss_during_own_lesson_blocks_release():
    trial = [
        {"flags": [True, False, False, False, True, True]},
        {"flags": [False, True, False, False, True, True]},
        {"flags": [True] * 6},
    ]
    assert not nx._retention(trial, [2, 2])["passed"]
