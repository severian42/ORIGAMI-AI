"""No Metal dependency. Independent guards for the continual MLX controller."""

from types import SimpleNamespace
import pytest
import origami
from origami.evolve.homeostasis import (
    schedule,
    diagnose,
    criterion,
    block_restore,
    shrink,
    HomeostasisConfig,
    HomeostaticLearner,
)
from origami.evolve.homeostasis_audit import retention, _bound
from origami.evolve.nexus import _atomic, digest, _file


def record(bits, m):
    return dict(
        bits=bits, margin=m, gaps=[3 if b else -1 for b in bits], fork=sum(m, [])
    )


def test_information_can_survive_a_response_bias():
    biased = record([True, False], [[10, -2]])
    usable = record([True, True], [[4, 4]])
    a, b = diagnose(biased), diagnose(usable)
    assert a["signal"] == b["signal"] == 4
    assert a["bias"] == 6 and b["bias"] == 0
    assert (a["masked"], a["available"], b["available"]) == (1, 0, 1)
    assert diagnose(record([False, False], [[-1, -2]]))["direction"] == 0
    with pytest.raises(ValueError):
        diagnose(record([True, False], [[float("inf"), 0]]))


def test_loss_forecast_and_veto_score():
    clean = record([True, False, True, True], [[1, -0.5], [2, 2]])
    risky = record([True, True, False, True], [[2, 1], [-2, 3]])
    layout = {"focus": (0, 1), "guard": (1, 2)}
    score, forecast = criterion(clean, risky, layout, "focus", ["guard"])
    assert forecast["guard"]["lost"] == 1
    assert forecast["guard"]["forecast"] == 1.0
    assert score < 0
    assert criterion(clean, clean, layout, "focus", ["guard"])[0] == 0
    assert diagnose(shrink(clean, (1, 2)))["n"] == 2


def test_rehearsal_never_splits_a_pair_or_reads_a_later_task():
    bank = SimpleNamespace(
        rows=[{"answer": str(i)} for i in range(40)],
        x=[[i] for i in range(40)],
        y=[[i] for i in range(40)],
    )
    task = {"current": list(range(7)), "old": list(range(7, 11))}
    a = schedule(bank, task, "current", [11, 12], 24, 313)
    assert a == schedule(bank, task, "current", [11, 12], 24, 313)
    assert all(
        len(i) == 6 and i[-1] in [11, 12] and set(i[:-1]) <= set(range(11)) for i in a
    )
    assert all(len(set(b[:-1]) & set(task["old"])) == 2 for b in a)
    assert set(i for b in a for i in b) == set(range(13))


def test_hold_reverts_every_factor_without_mutating_parent():
    init = {"a": 1, "b": 2, "c": 3}
    new = {"a": 3, "b": 4, "c": 5}
    assert block_restore(init, new, 1, {"a": 1, "b": 1, "c": 2}) == dict(a=1, b=2, c=5)
    assert new["a"] == 3 and init["b"] == 2


def test_live_guard_catches_recovered_loss_and_missing_pair():
    def stage(t, g):
        return {"lesson": {"flags": list(t)}, "guard": {"flags": list(g)}}

    x = stage([0, 0], [1, 1])
    y = stage([1, 1], [1, 0])
    z = stage([1, 1], [1, 1])
    score = lambda trace: retention(trace, ["lesson", "lesson"], ["guard"])
    assert score([x, z, z])["passed"]
    assert not score([x, y, z])["passed"]
    assert score([x, y, z])["skills"]["guard"]["ever_lost"] == 1
    assert not score([x, x, stage([1, 0], [1, 1])])["paired_evidence"]
    with pytest.raises(ValueError):
        score([x])


@pytest.mark.parametrize(
    "kw",
    [
        {"steps": 1},
        {"rank": 0},
        {"seed": True},
        {"depth": 0},
        {"lr": float("nan")},
        {"mode": "invalid"},
        {"max_norm": 2},
        {"strength": -1},
    ],
)
def test_limits(kw):
    with pytest.raises(ValueError):
        HomeostasisConfig(**kw)


def test_no_mutable_initialization_settings():
    learner = HomeostaticLearner.__new__(HomeostaticLearner)
    learner._shape = (3, 16, 73)
    learner.config = HomeostasisConfig(depth=2)
    learner.n = object()
    with pytest.raises(ValueError):
        learner.generate(["ok"])
    learner.close()
    with pytest.raises(RuntimeError):
        learner.generate(["ok"])


def test_decision_verifier_recomputes_winner(tmp_path):
    spec = dict(
        schema="origami.homeostasis/1",
        config=vars(HomeostasisConfig(steps=4, depth=1)),
        base="base",
        panel="panel",
        order=["lesson"],
        protect=["guard"],
    )
    info = dict(**spec, completed=1, binding=digest(spec), research_only=True)
    _atomic(tmp_path / "run.json", info)
    stage = tmp_path / "v001"
    stage.mkdir()
    ck = stage / "selected.safetensors"
    ck.write_bytes(b"checker fixture")
    before = record([True, False, True, True], [[1, -1], [2, 2]])
    after = record([True, True, True, True], [[3, 4], [2, 2]])
    ranges = {"lesson": (0, 1), "guard": (1, 2)}
    score, risk = criterion(before, after, ranges, "lesson", ["guard"])
    trial = dict(score=score, risk=risk, norm=0.01, dev=after)
    event = dict(
        visit=1,
        binding=info["binding"],
        lesson="lesson",
        sha256=_file(ck),
        choice="step1",
        dev_ranges=ranges,
        candidates=dict.fromkeys(["step1", "step2", "step4", "hold35"], trial),
        before=before,
        losses=[0.2] * 4,
        batches=[[0, 1]] * 4,
        seconds=1.0,
        work={"updates": 4},
        selected={k: diagnose(shrink(after, v)) for k, v in ranges.items()},
    )
    _atomic(stage / "decision.json", event)
    assert origami.verify_homeostasis(tmp_path)["work"]["updates"] == 4
    event["choice"] = "keep"
    _atomic(stage / "decision.json", event)
    with pytest.raises(ValueError, match="decision"):
        origami.verify_homeostasis(tmp_path)
    ck.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        origami.verify_homeostasis(tmp_path)
    info["base"] = "changed"
    _atomic(tmp_path / "run.json", info)
    with pytest.raises(ValueError, match="binding"):
        _bound(tmp_path)
