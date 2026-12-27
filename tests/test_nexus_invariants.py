"""No accelerator or downloads needed for the core relationship contract."""

import copy, hashlib, json
from pathlib import Path
import pytest
import numpy as np
from origami import (
    ConsolidationConfig,
    InvariantLearner,
    score_families,
    verify_consolidation,
)
from origami.evolve import consolidation as c


def family(tag):
    views = {}
    for view in c.VIEWS:
        answers = ["A", "B"]
        if view == "roles":
            answers.reverse()
        if view == "uncertain":
            answers[0] = "clarify"
        if view == "composition":
            answers = ["B then A", "A then B"]
        views[view] = [
            dict(prompt=f"{tag} {view} {i}", answer=value)
            for i, value in enumerate(answers)
        ]
    return dict(key=tag, views=views)


def test_completeness_requires_each_orientation_and_stop():
    g = family("a")
    pred = [r["answer"] for k in c.VIEWS for r in g["views"][k]]
    assert score_families([g], pred)["complete"] == 1
    for j in range(14):
        failed = pred.copy()
        failed[j] = None
        v = score_families([g], failed)
        assert (v["complete"], v["pairs"], v["exact"], v["worst"]) == (0, 6, 13, 0)
    with pytest.raises(ValueError):
        score_families([g], pred[:-1])


def test_contract_and_disjointness():
    a = family("a")
    b = family("b")
    for k in ("roles", "wording", "irrelevant"):
        bad = copy.deepcopy(b)
        bad["views"][k].reverse()
        with pytest.raises(ValueError):
            score_families([bad], [None] * 14)
    bad = copy.deepcopy(b)
    del bad["views"]["competing"]
    with pytest.raises(ValueError):
        score_families([bad], [])
    with pytest.raises(ValueError, match="family key"):
        score_families([a, family(" A ")], [])
    b["views"]["anchor"][0]["prompt"] = "a  ANCHOR  0"
    with pytest.raises(ValueError, match="Overlapping"):
        score_families([a, b], [])
    with pytest.raises(ValueError):
        score_families([], [])


@pytest.mark.parametrize(
    "bad",
    [
        dict(rounds=True),
        dict(steps=6),
        dict(gate="unknown"),
        dict(lr=float("nan")),
        dict(focus="all"),
        dict(objective="all"),
    ],
)
def test_bounds(bad):
    with pytest.raises(ValueError):
        ConsolidationConfig(**bad)


def test_retain_whole_families_when_average_would_improve():
    before = [True] * 14 + [False] * 14 + [True, False]
    after = [False] + [True] * 13 + [True] * 12 + [False, False] + [True, False]
    mean = c._compare(before, after, 2, "accuracy")
    group = c._compare(before, after, 2, "invariant")
    assert not mean["reasons"] and "broken_family" in group["reasons"]
    after[-2:] = [False, True]
    for gate in ("accuracy", "invariant"):
        assert "lost_guard" in c._compare(before, after, 2, gate)["reasons"]
    assert c._compare(before, before, 2, "invariant")["reasons"] == ["no_gain"]


def test_rotating_advantage_detected():
    before = np.zeros((4, 7, 2), bool)
    for i in range(7):
        before[i % 4, i] = True
    after = np.ones_like(before)
    after[:, 4, :] = False
    v = c._compare(before.ravel(), after.ravel(), 4, "invariant")
    assert v["score"] > 0 and v["reasons"] == ["weaker_floor"]


def measurement(bits):
    return dict(
        bits=bits,
        margin=[[1.0, 2.0] for _ in range(len(bits) // 2)],
        gaps=[2.0] * len(bits),
    )


def test_weak_view_and_matched_schedule():
    m = measurement([True] * 28)
    m["bits"][8] = False
    weak = c._diagnose(m, 2)["weakest"]
    assert weak == "composition"
    for view in c.VIEWS:
        x = c._schedule(ConsolidationConfig(), 2, 4, 3, view)
        z = c._schedule(ConsolidationConfig(focus="uniform"), 2, 4, 3, view)
        assert len(x) == 32
        for a, b in zip(x, z):
            assert a[:14] == b[:14] and a[16:] == b[16:]
            assert a[0] // 7 != a[7] // 7
            assert all(
                a[i] // 7 == b[i] // 7 and a[i] % 7 == c.VIEWS.index(view)
                for i in (14, 15)
            )
            assert all(28 <= j < 31 for j in a[16:])
    m["margin"][0][0] = float("inf")
    with pytest.raises(ValueError):
        c._diagnose(m, 2)


def test_hold_before_or_after_confirmation():
    bad = measurement([False] * 28)
    good = measurement([True] * 28)
    opts = dict(half=dict(norm=0.02, dev=good), full=dict(norm=0.3, dev=good))
    cfg = ConsolidationConfig()
    assert c._shortlist(bad, opts, cfg, 2) == "half"
    assert c._shortlist(good, opts, cfg, 2) == "keep"
    # Every calibration row improved. A lost confirmation guard still vetoes it.
    v = c._decision(
        cfg, ["x"] * 30, ["y"] * 28 + ["x", "x"], ["x"] * 29 + [None], 2, "half"
    )
    assert v["choice"] == "keep" and v["guard_lost"] == 1


def test_audit_excludes_prior_questions_even_if_renamed():
    a = family("a")
    x = InvariantLearner.__new__(InvariantLearner)
    x.config = ConsolidationConfig()
    x._shape = (3, 16, 73)
    x.n = object()
    x._seen = c._exclusions(set(), {"a anchor 0"})
    a["key"] = "new-key"
    with pytest.raises(ValueError, match="overlaps"):
        x.audit([a])
    x.close()
    with pytest.raises(RuntimeError):
        x.generate(["x"])


def test_audit_ledger_replays_gate_and_checks_fold_bytes(tmp_path):
    # The local CPU verifier needs only the safetensors wire layout.
    cfg = ConsolidationConfig(rounds=1, steps=4)
    payload = np.zeros(2, dtype="<f4").tobytes()
    meta = dict(base="test")
    stamp = hashlib.sha256(
        json.dumps(meta, sort_keys=True).encode() + b"w" + payload
    ).hexdigest()
    spec = dict(
        config=c.asdict(cfg),
        teach=2,
        dev=2,
        confirm=2,
        rehearsal=2,
        guards=2,
        expected=["a"] * 30,
        initial=[None] * 30,
        zero=stamp,
        base="test",
    )
    binding = c.digest(spec)
    h = json.dumps(
        dict(
            __metadata__=dict(meta, identifier=stamp, audit_digest=binding),
            w=dict(data_offsets=[0, 8], dtype="F32", shape=[2]),
        )
    ).encode()
    slot = tmp_path / "round-001"
    slot.mkdir()
    f = slot / "selected.safetensors"
    f.write_bytes(len(h).to_bytes(8, "little") + h + payload)
    m = measurement([False] * 28)
    d = c._decision(cfg, spec["expected"], spec["initial"], spec["initial"], 2, "keep")
    opt = dict(dev=m, norm=0.01)
    e = dict(
        index=0,
        binding=binding,
        weights=c._file(f),
        tensor_digest=stamp,
        before=m,
        weakest="anchor",
        batches=c._schedule(cfg, 0, 2, 1, "anchor"),
        losses=[1.0] * 4,
        options=dict(half=opt, full=opt),
        shortlist="keep",
        live=spec["initial"],
        decision=d,
        work=dict(updates=4),
    )

    def save():
        c._atomic(slot / "decision.json", e)
        c._atomic(
            tmp_path / "run.json",
            dict(
                schema="origami.consolidation/1",
                spec=spec,
                binding=binding,
                events=[c.digest(e)],
                research_only=True,
            ),
        )

    save()
    assert verify_consolidation(tmp_path)["complete"]
    e["decision"]["choice"] = "full"
    save()
    with pytest.raises(ValueError):
        verify_consolidation(tmp_path)
    e["decision"]["choice"] = "keep"
    f.write_bytes(f.read_bytes()[:-1] + b"1")
    e["weights"] = c._file(f)
    save()
    with pytest.raises(ValueError):
        verify_consolidation(tmp_path)
