"""Finite separation, controlled failure, qualification and persistence."""

from dataclasses import replace
import hashlib, json
import numpy as np
import pytest
from origami.api import Nexus
from origami.nexus import Budget
from origami.nexus.experience import Pair
from origami.nexus.isolation import isolate, Isolation


def pair(i, role, skill="copy", mode="plain"):
    name = f"{skill}-{mode}-{i}"
    return dict(
        skill=skill,
        role=role,
        group=name,
        cases=[dict(prompt=f"{name} {a}", answer=a) for a in ("yes", "no")],
    )


def label(p, a):
    return p.endswith(" " + a)


def read(p):
    s = 1 if label(p, "yes") else -1
    if "flip" in p:
        return [-0.8 * s, 0.6], [0, 0.3 * s], 0
    if "scalar" in p:
        return [-s, 0], [0, 2.5 * s], 0
    if "conflict" in p:
        return [-s, 0], [0, 0.1 * s], 0
    if "weak" in p:
        return [s, 0], [0, -3.9], 0
    return [s, 0], [0, -1], 0


def build(reader=read, budget=Budget()):
    return Nexus(reader, identity="fixture", verify=label, version="v1", budget=budget)


def lesson(**kwargs):
    a = build(**kwargs)
    a.learn([pair(0, "protect", "guard")])
    assert (
        a.learn(
            [pair(i, r) for i, r in enumerate(("teach", "practice", "dev", "check"), 1)]
        )["decision"]
        == "consolidate"
    )
    return a


def fresh(mode="flip"):
    return [pair(i, "test") for i in range(50, 54)] + [
        pair(i, "test", "guard", mode) for i in range(61, 65)
    ]


@pytest.mark.parametrize("mode,method", [("flip", "conditional"), ("scalar", "scalar")])
def test_end_to_end(mode, method, tmp_path):
    a = lesson()
    p = f"{mode} yes"
    parent = a.decide(p)
    assert parent.answer == "no"
    w = a.weights
    repair = [pair(11, "repair", "guard", mode)]
    r = a.isolate(repair)
    assert r["evidence"]["method"] == method and r["prior_pairs"] == 2
    assert r["reads"] == 2 and r["evidence"]["resolved"]
    np.testing.assert_array_equal(a.weights, w)
    assert a.decide(p).answer == "yes" and a.decide(p).action == "isolate"
    trace = a.explain(p)
    assert 0 <= trace["strength"] < trace["switch"] < 1
    assert trace["applied"] == a.decide(p).margin
    assert a.decide(p, min_margin=10).answer is None
    for op in [
        lambda: a.learn([]),
        lambda: a.plan([]),
        lambda: a.isolate(repair),
        lambda: a.course(None, test=[]),
        lambda: a.investigate([], contrast=lambda x: x),
    ]:
        with pytest.raises(ValueError):
            op()
    with pytest.raises(ValueError, match="qualification"):
        a.save(tmp_path / "no", serving=True)
    private = tmp_path / "private"
    b = build().restore(private, sha256=a.save(private))
    assert b.history == a.history and b.decide(p) == a.decide(p)
    with pytest.raises(ValueError, match="overlaps"):
        b.qualify([*fresh(mode), dict(repair[0], role="test")])
    assert b.qualify(fresh(mode))["passed"]
    public = tmp_path / "public"
    pin = b.save(public, serving=True)
    assert "prompt" not in public.read_text() and "guard" not in public.read_text()
    reads = []
    c = build(reader=lambda t: reads.append(t) or read(t)).restore(public, sha256=pin)
    c.verify = lambda *args: pytest.fail("Verifier used at inference")
    assert c.decide(p) == a.decide(p) and reads == [p]
    with pytest.raises(ValueError):
        c.isolate(repair)
    b.undo()
    assert b.decide(p) == parent and len(b.history) == 2
    with pytest.raises(ValueError, match="overlaps"):
        b.isolate(repair)
    with pytest.raises(ValueError, match="qualification"):
        b.save(tmp_path / "again", serving=True)


def test_incompatible_observations_are_not_promoted():
    a = lesson()
    history = a.history
    repair = [pair(5, "repair", "copy", "conflict")]
    r = a.isolate(repair)
    assert r["decision"] == "abstain" and not r["evidence"]["resolved"]
    assert history == a.history
    with pytest.raises(ValueError):
        a.qualify(fresh() + [dict(repair[0], role="test")])


def test_lost_fix_can_veto_even_with_zero_frozen_losses(tmp_path):
    a = lesson()
    a.isolate([pair(10, "repair", "guard", "scalar")])
    q = a.qualify(fresh("scalar") + [pair(55, "test", "copy", "weak")])
    assert not q["passed"] and q["scores"]["copy"]["candidate"]["losses"] == 0
    assert ["copy", "lost_original_success"] in q["reasons"]
    with pytest.raises(ValueError, match="qualification"):
        a.save(tmp_path / "bad", serving=True)


def test_review_requires_distinct_complete_verified_groups_and_budget():
    a = lesson(budget=Budget(reads=8))
    a.read = lambda p: pytest.fail("Invalid case passed admission")
    for data in (
        [],
        [pair(11, "test")],
        [pair(1, "repair")],
        [pair(i, "repair") for i in range(30, 35)],
    ):
        with pytest.raises(ValueError):
            a.isolate(data)
    a.verify = lambda *args: True
    with pytest.raises(ValueError, match="ambiguous"):
        a.isolate([pair(21, "repair")])
    with pytest.raises(ValueError):
        build().isolate([pair(1, "repair")])
    with pytest.raises(ValueError):
        lesson(budget=Budget(max_lessons=2)).isolate([pair(5, "repair")])


def test_replay_verifies_even_when_new_pin_is_provided(tmp_path):
    a = lesson()
    a.isolate([pair(10, "repair", "guard", "flip")])
    path = tmp_path / "record"
    a.save(path)
    data = json.loads(path.read_text())
    data["events"][-1]["receipt"]["policy"] = "bad"
    path.write_text(json.dumps(data))
    restored = build()
    with pytest.raises(ValueError, match="Replay differs"):
        restored.restore(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert restored.history == [] and restored.weights is None


def test_exact_thresholds_and_ties():
    anchor = Pair("a", "a", "dev", np.eye(2), np.array([-0.6, -0.7]), np.array([1, -1]))
    p, r = isolate([anchor], np.ones(2))
    assert p.method == "scalar" and p.offset == pytest.approx(0.65)
    assert r["interval"]["lower_row"] == 0 and r["interval"]["upper_row"] == 1
    for base in ([0, -1], [-0.9, -0.1], [-0.5, -0.5]):
        rec = replace(anchor, base=np.array(base, dtype=float))
        p, r = isolate([rec], np.ones(2))
        assert r["resolved"] and r["opportunities"] == r["risks"] == 1
        assert np.all((rec.base + p.strength(rec.x)) * rec.sign > 0)
    p, r = isolate([anchor], np.zeros(2))
    assert p.method == "preserve" and r["opportunities"] == 0
    for bad in (
        [],
        [anchor] * 257,
        [replace(anchor, sign=np.ones(2))],
        [replace(anchor, x=np.zeros((2, 2)))],
    ):
        with pytest.raises(ValueError):
            isolate(bad, np.ones(2))


def test_bounded_response_and_scalar_certificate_against_breakpoints():
    rng = np.random.default_rng(412)
    for _ in range(32):
        y = np.array([1, -1])
        rows = [
            Pair(
                str(i),
                "s",
                "dev",
                np.array([[1.0, 0.0], [1.0, 0.0]]),
                -rng.uniform(size=2),
                y,
            )
            for i in range(4)
        ]
        w = np.ones(2)
        plan, r = isolate(rows, w)
        feasible = max(-p.base[0] for p in rows) < min(-p.base[1] for p in rows)
        assert r["interval"]["feasible"] == feasible
        assert r["resolved"] == feasible
        a = plan.strength(rng.normal(size=(200, 2)))
        assert np.all((a >= 0) & (a <= 1))
    for args in [
        ("scalar", 1.1),
        ("preserve", 0.1),
        ("conditional", 0, ()),
        ("scalar", float("nan")),
        ("conditional", 0, [float("inf")]),
    ]:
        with pytest.raises(ValueError):
            Isolation(*args)
