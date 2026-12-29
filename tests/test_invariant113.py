"""Regression checks for grouped review, finite preservation and cross-wording export."""

import hashlib, json, runpy
from pathlib import Path
import numpy as np
import pytest
from origami.nexus.invariant import Inquiry, ViewGeometry, contact
from origami.nexus.isolation import Isolation
from origami.nexus.discovery import design

fixture = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/invariant113/demo.py")
)
prepared, create, fresh = [fixture[k] for k in ("prepared", "create", "fresh")]
POOL = [("direct 15 14", "reverse 15 14"), ("direct 22 23", "reverse 22 23")]


def review(row):
    return "yes" if fixture["check"](row[0], "yes") else "no"


def update(m):
    return m.discover_views(POOL, review=review, limit=2)


def test_opposite_actions_same_truth_without_runtime_pair_or_labels(tmp_path):
    m = prepared()
    start = m.history
    weights = m.weights
    before = m.decide("direct-new 70 69")
    logged = []
    m.read = lambda p: logged.append(p) or fixture["read"](p)
    result = update(m)
    assert result["decision"] == "discover_views"
    assert logged == [p for g in POOL for p in g]
    assert all(q["apply"] == q["preserve"] == 1 for q in result["trace"])
    assert (
        result["protection"]["losses"] == result["protection"]["avoidable_losses"] == 0
    )
    assert result["reads"] == result["checked_views"] == 4 and result["reviews"] == 2
    np.testing.assert_array_equal(weights, m.weights)
    path = tmp_path / "private"
    restored = create().restore(path, sha256=m.save(path))
    assert restored.history == m.history
    with pytest.raises(ValueError):
        restored.save(tmp_path / "early", serving=True)
    report = restored.qualify(fresh())
    assert report["passed"] and report["across_views"]["new"] == dict(
        incidents=4,
        prior=0,
        candidate=4,
        fixed=4,
        lost=0,
        unreachable=0,
        opposite_actions=8,
    )
    assert report["incidents"] == 12 and report["pairs"] == 16
    serving = tmp_path / "serving"
    digest = restored.save(serving, serving=True)
    assert all(
        k not in json.loads(serving.read_text())
        for k in ("events", "pool", "sizes", "trace", "answers")
    )
    live = create().restore(serving, sha256=digest)
    logged.clear()
    live.verify = lambda *args: pytest.fail("Verifier at serving")
    live.read = m.read
    assert before.answer == "no" and live.decide("direct-new 70 69").answer == "yes"
    assert logged == ["direct-new 70 69"]
    with pytest.raises(ValueError):
        update(live)
    restored.undo()
    assert restored.history == start and restored.decide("direct-new 70 69") == before
    with pytest.raises(ValueError):
        update(restored)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        ["direct 5 6"],
        [("direct 5 6",)],
        [("direct 5 6", "DIRECT   5 6")],
        [("raw 2 3", "direct 5 6")],
        [("legacy 9 10", "reverse 9 10")],
        [tuple(f"direct {i} 2" for i in range(5))],
    ],
)
def test_exclusion_precedes_read(bad):
    m = prepared()
    m.read = lambda p: pytest.fail("Read before validating groups")
    with pytest.raises(ValueError):
        m.discover_views(bad, review=review)


def test_refusals_use_budget_and_block_unreviewed_overlap():
    m = prepared()
    for k in (True, 9, -1):
        with pytest.raises(ValueError):
            m.discover_views(POOL, review=review, limit=k)
    history = m.history

    def unavailable(prompts):
        assert isinstance(prompts, tuple)
        with pytest.raises(ValueError):
            m.undo()
        with pytest.raises(ValueError):
            update(m)
        return None

    r = m.discover_views(POOL, review=unavailable, limit=1)
    assert r["decision"] == "abstain" and r["reviews"] == 1 and not r["verified"]
    assert m.history == history
    with pytest.raises(ValueError):
        m.discover_views([POOL[1]], review=review)


def test_ambiguous_or_changed_fact_rejected_with_reservation():
    for f in [lambda m: None, lambda m: setattr(m, "verify", lambda p, a: True)]:
        m = prepared()
        f(m)
        before = m.history
        with pytest.raises(ValueError, match="verification"):
            m.discover_views([("direct 26 24", "reverse 24 26")], review=review)
        assert m.history == before
        with pytest.raises(ValueError, match="exposed"):
            m.discover_views([("direct 26 24", "reverse 26 24")], review=review)


def test_qualification_counts_real_pairs_and_rejects_collapsed_or_reused_evidence():
    m = prepared()
    update(m)
    panel = fresh()
    with pytest.raises(ValueError):
        m.qualify([r for r in panel if r["group"] != "direct-new-61"])
    with pytest.raises(ValueError):
        m.qualify([r for r in panel if r["skill"] != "new"])
    panel[-1]["cases"][0]["views"][1] = POOL[0][0]
    with pytest.raises(ValueError, match="overlap"):
        m.qualify(panel)
    for c in panel[-1]["cases"]:
        c["views"] = c["views"][:1]
    with pytest.raises(ValueError):
        m.qualify(panel)
    panel[-1]["cases"][0] = {"prompt": "direct 77 43", "answer": "yes"}
    with pytest.raises(ValueError):
        m.qualify(panel)
    assert m.qualify(fresh())["passed"]


def test_exposed_prompt_and_review_boundaries_cannot_be_replayed_as_fresh(tmp_path):
    m = prepared()
    update(m)
    p = tmp_path / "trace"
    m.save(p)
    original = json.loads(p.read_text())
    for field, bad in [
        ("sizes", [4]),
        ("sizes", [1, 3]),
        ("pool", list(reversed(original["events"][-1]["pool"]))),
    ]:
        d = json.loads(json.dumps(original))
        d["events"][-1][field] = bad
        p.write_text(json.dumps(d))
        b = create()
        with pytest.raises(ValueError):
            b.restore(p, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        assert not b.history


def test_single_failure_in_second_view_blocks_export(tmp_path):
    m = prepared()
    update(m)
    before = m.read
    # The second expression loses the correct full-strength answer.
    m.read = lambda p: (
        ([0.8, 0, 0.6, 0], [0, -0.25], 0) if p == "reverse-new 61 60" else before(p)
    )
    audit = m.qualify(fresh())
    assert not audit["passed"] and ["new", "lost_original_success"] in audit["reasons"]
    with pytest.raises(ValueError):
        m.save(tmp_path / "blocked", serving=True)


def test_solution_matches_dense_lagrange_system_with_shield_and_signed_view_metric():
    rng = np.random.default_rng(113)
    x = rng.normal(size=(12, 30))
    x /= np.linalg.norm(x, axis=1)[:, None]
    protected = rng.normal(size=(5, 31))
    d = np.tile([-1.0, 1.0, -0.6], 4)
    prior = Isolation("scalar", 0.5)
    bank = (x, -0.5 * d, d)
    g = ViewGeometry(bank, [(1, 2, 3)] * 4, prior, protected)
    p, stats = g.solution({0: "yes", 3: "no"})
    h = design(x)
    c = h * (d / np.hypot(d, 0.5))[:, None]
    c -= np.repeat(c.reshape(4, 3, -1).mean(1), 3, axis=0)
    v = np.r_[p.offset - 0.5, p.direction]
    sign = np.r_[np.sign(d[:3]), -np.sign(d[-3:])]
    a = h[[0, 1, 2, 9, 10, 11]] * sign[:, None]
    slack = a @ v - 0.05
    assert min(slack) > -1e-8
    constraints = np.vstack([protected, a[slack < 1e-8]])
    rhs = np.r_[np.zeros(5), np.full(len(constraints) - 5, 0.05)]
    gram = np.eye(31) + 8 * c.T @ c
    kkt = np.block(
        [[gram, constraints.T], [constraints, np.zeros((len(rhs), len(rhs)))]]
    )
    expected = np.linalg.solve(kkt, np.r_[np.zeros(31), rhs])
    np.testing.assert_allclose(v, expected[:31], atol=1e-8)
    assert max(expected[36:]) < 1e-8 and np.isclose(stats["energy"], v @ gram @ v)


def test_impossible_constraints_and_shared_endpoint_errors():
    x = np.ones((4, 1))
    b = np.array([0.5, -0.5, -1.0, 0.0])
    d = np.array([-1.0, 1.0, 0.2, 1.0])
    bank = (x, b, d)
    g = ViewGeometry(bank, [(1, 2), (3, 4)], Isolation("scalar", 0.0), [])
    agent = Inquiry(g)
    assert agent.choose() == 0
    agent.observe(0, "yes")
    p, info = g.solution(agent.labels)
    assert p is None and info["reason"] == "unresolved_constraints"
    assert agent.choose() is None
    assert contact(bank, g, {1: "yes"}, g.prior) == dict(
        correct=0, unreachable=1, avoidable_losses=1
    )


def test_no_disagreement_does_not_consume_labels():
    m = prepared()
    result = m.discover_views(
        [("legacy 30 31", "legacy 31 32")],
        review=lambda _: pytest.fail("Spent a review on a protected row"),
    )
    assert result["decision"] == "abstain" and not result["reviews"]


def test_public_report_reconciles_across_independent_family_blocks():
    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks/invariant113.json"
        ).read_text()
    )
    assert set(data) == {"inkling", "qwen"}
    for model in data.values():
        arms = model["arms"]
        primary = arms["transfer"]
        assert len(set(model["families"])) == 18
        assert primary["robust"] == model["check"]["robust"]
        assert model["ceiling"] + model["check"]["impossible"] == 180
        for name, a in arms.items():
            assert sum(a["families"]) == a["robust"] <= model["ceiling"]
            assert a["both"] * 2 + a["breaks"] == a["a"][0] + a["b"][0]
            assert a["reviews"] <= 8 and sum((a["reviewed"][1], a["rest"][1])) == 216
            if name in model["comparisons"]:
                delta = np.subtract(primary["families"], a["families"])
                draws = np.random.default_rng(113).choice(delta, (10000, 18)).sum(1)
                record = model["comparisons"][name]
                assert record["fixed"] - record["lost"] == sum(delta)
                np.testing.assert_allclose(
                    [sum(delta), *np.percentile(draws, [2.5, 97.5])], record["delta95"]
                )
        if "gate" in model:
            rows = [model["gate"][k] for k in model["families"]]
            assert sum(r["unreachable"] for r in rows) == model["check"]["impossible"]
            assert (
                sum(r["opposite_actions"] for r in rows) == model["influence"]["mixed"]
            )
