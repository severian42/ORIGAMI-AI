"""Active interference isolation including verifier, cost, qualification and rollback."""

import json, hashlib
import numpy as np
import pytest
from origami.api import Nexus
from origami.nexus import Budget
from origami.nexus.discovery import Investigation, project
from origami.nexus.isolation import Isolation


def answer(p):
    name, x, y = p.split()
    return "yes" if int(x) > int(y) else "no"


def read(p):
    mode = p.split()[0]
    s = 1 if answer(p) == "yes" else -1
    if mode == "west":
        return [-0.8 * s, 0.6, 0], [0, 0.3 * s], 0
    if mode == "east":
        return [-0.8 * s, 0, 0.6], [0, 0.3 * s], 0
    if mode == "other":
        return [0.8 * s, 0, 0.6], [0, -0.25], 0
    return [s, 0, 0], [0, -1], 0


def pair(i, r, mode, skill=None):
    return dict(
        role=r,
        skill=skill or mode,
        group=f"case-{mode}-{i}",
        cases=[
            dict(prompt=f"{mode} {x} {y}", answer=a)
            for x, y, a in [(i + 1, i, "yes"), (i, i + 1, "no")]
        ],
    )


def create(reader=read, **budget):
    return Nexus(
        reader,
        identity="fixed",
        version="grade",
        verify=lambda p, a: answer(p) == a,
        budget=Budget(**budget),
    )


def trained(**kw):
    m = create(**kw)
    m.learn([pair(11, "protect", "north", "west")])
    m.learn([pair(i, r, "north") for i, r in enumerate(("teach", "dev", "check"))])
    m.isolate([pair(17, "repair", "west")])
    return m


POOL = ["north 15 16", "east 24 25", "east 25 24"]


def fresh():
    return [
        pair(i, "test", s) for s in ("north", "east", "west") for i in range(61, 65)
    ]


def test_single_read_corrects_opposing_unseen_endpoint_and_replays(tmp_path):
    reads = []
    m = trained(reader=lambda p: reads.append(p) or read(p))
    p = "east 100 90"
    original = m.decide(p)
    assert original.answer == "no"
    before = m.history
    reads.clear()
    calls = []
    log = m.discover(POOL, limit=1, review=lambda q: calls.append(q) or answer(q))
    assert log["decision"] == "discover" and calls == [POOL[1]] and reads == POOL
    assert log["trace"][0]["other_switches"] == 1 and log["protection"]["losses"] == 0
    assert log["disagreements"] == 2 and log["reads"] == 3 and log["verified"] == 1
    assert m.decide(p).answer == "yes" and m.explain(p)["applied"] == m.decide(p).margin
    assert before == m.history[:-1]
    private = tmp_path / "journal"
    pin = m.save(private)
    b = create().restore(private, sha256=pin)
    assert b.history == m.history and b.decide(p) == m.decide(p)
    with pytest.raises(ValueError):
        b.discover(["east 26 25"], review=answer)
    with pytest.raises(ValueError):
        b.qualify(fresh() + [pair(24, "test", "east")])
    with pytest.raises(ValueError):
        b.qualify(fresh() + [pair(15, "test", "north")])
    with pytest.raises(ValueError):
        b.save(tmp_path / "refused", serving=True)
    audit = b.qualify(fresh())
    assert audit["passed"] and audit["scores"]["east"]["prior_losses"] == 0
    path = tmp_path / "production"
    digest = b.save(path, serving=True)
    assert "pool" not in path.read_text() and "east" not in path.read_text()
    restored = create().restore(path, sha256=digest)
    restored.verify = lambda *args: pytest.fail("Oracle at inference")
    assert restored.decide(p) == b.decide(p)
    b.undo()
    assert b.history == before and b.decide(p) == original
    with pytest.raises(ValueError):
        b.discover(POOL, review=answer)
    b.undo()
    assert b.decide(p).action == "receiver"


def test_invisible_oracle_cannot_be_replaced_with_model_agreement():
    model = trained()
    log = model.history
    with pytest.raises(ValueError, match="Unverified"):
        model.discover(POOL, review=lambda p: "yes" if answer(p) == "no" else "no")
    assert model.history == log
    with pytest.raises(ValueError):
        model.discover(POOL, review=answer)
    with pytest.raises(ValueError):
        model.discover(["east 27 28"], review=lambda p: True)


def test_budget_consumed_for_unresolved_history_preserved():
    model = trained(discovery_reviews=1)
    history = model.history
    calls = []
    result = model.discover(POOL, review=lambda p: calls.append(p))
    assert (
        result["decision"] == "abstain"
        and len(calls) == result["reviews"] == 1
        and not result["verified"]
    )
    assert model.history == history
    with pytest.raises(ValueError):
        model.qualify(fresh() + [pair(15, "test", "north")])
    with pytest.raises(ValueError):
        model.discover(["east 16 18"], review=answer, limit=2)


def test_read_and_overlap_guards_precede_callbacks():
    m = trained(reads=6)
    m.read = lambda p: pytest.fail("Should fail before the first read")
    for pool in [
        [],
        ["east 1 2", "EAST  1  2"],
        ["north 1 2"],
        ["west 17 18"],
        [f"east {i} 90" for i in range(7)],
        "not a pool",
    ]:
        with pytest.raises(ValueError):
            m.discover(pool, review=answer)
    with pytest.raises(ValueError):
        create().discover(POOL, review=answer)
    with pytest.raises(ValueError):
        Budget(discovery_reviews=33)
    with pytest.raises(ValueError):
        m.discover(POOL, review=answer, limit=True)


def test_no_switch_no_free_dimension_or_reentrant_update():
    m = trained()
    for pool in [["north 31 30"], ["west 33 34"]]:
        r = m.discover(pool, review=lambda p: pytest.fail("Spent review"))
        assert r["decision"] == "abstain" and r["reviews"] == 0

    def nested(p):
        with pytest.raises(ValueError):
            m.undo()
        with pytest.raises(ValueError):
            m.discover(POOL, review=answer)
        return answer(p)

    assert m.discover(POOL, review=nested)["reviews"] == 1


def test_veto_and_replay_tampering(tmp_path):
    m = trained()
    m.discover(POOL, review=answer)
    outside = fresh() + [pair(72, "test", "other", "north")]
    result = m.qualify(outside)
    assert (
        not result["passed"] and ["north", "lost_isolated_success"] in result["reasons"]
    )
    with pytest.raises(ValueError):
        m.save(tmp_path / "bad", serving=True)
    file = tmp_path / "private"
    m.save(file)
    d = json.loads(file.read_text())
    d["events"][-1]["receipt"]["trace"][0]["outcome"] = "yes"
    file.write_text(json.dumps(d))
    receiver = create()
    with pytest.raises(ValueError):
        receiver.restore(file, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    assert receiver.history == []


def test_unsupervised_noop_cannot_pass_as_acquisition():
    m = trained()
    m.discover(POOL, review=answer)
    test = [p for p in fresh() if p["skill"] != "east"]
    assert ["discovery", "no_new_pair_gain"] in m.qualify(test)["reasons"]


def test_projection_interpolates_and_matches_independent_full_solve():
    rng = np.random.default_rng(112)
    x = rng.normal(size=(18, 25))
    x /= np.linalg.norm(x, axis=1)[:, None]
    b = rng.uniform(0.05, 0.8, len(x))
    d = -np.ones_like(b)
    basis = rng.normal(size=(6, x.shape[1] + 1))
    prior = Isolation("scalar", 0.5)
    fit = Investigation((x, b, d), prior, basis)
    initial = fit.direction.copy()
    idx = []
    target = []
    for _ in range(8):
        j = fit.choose()
        idx.append(j)
        verdict = "yes" if j % 2 else "no"
        target.append(b[j] + (-fit.width if j % 2 else fit.width))
        fit.observe(j, verdict)
        rows = np.vstack([basis, fit.raw[idx]])
        expected = (
            initial
            + np.linalg.lstsq(
                rows,
                np.r_[np.zeros(len(basis)), np.array(target) - fit.raw[idx] @ initial],
                rcond=None,
            )[0]
        )
        np.testing.assert_allclose(expected, fit.direction, atol=1e-10)
    np.testing.assert_allclose(project(fit.raw, basis) @ basis.T, 0.0, atol=1e-10)
    np.testing.assert_allclose(fit.kernel, fit.basis @ fit.basis.T, atol=1e-10)
    assert fit.reviewed_losses((x, b, d), fit.policy()) == 0


def test_ties_never_trigger_pointless_verification():
    fit = Investigation(
        (np.eye(3), np.array([0.0, 1.0, -2.0]), np.array([1.0, -1.0, 0.5])),
        Isolation("scalar", 0.5),
        [],
    )
    assert fit.choose() is None


def test_review_range_matches_all_counterfactual_verdicts():
    from origami.nexus.discovery import reach
    from itertools import product

    rng = np.random.default_rng(873)
    x = rng.normal(size=(19, 17))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    b = np.linspace(0.1, 0.9, len(x))
    d = -np.ones_like(b)
    start = Isolation("scalar", 0.33)
    history = np.eye(18)[:3]

    def path(labels):
        a = Investigation((x, b, d), start, history)
        for i, label in enumerate(labels):
            a.observe(i, label)
        return a

    actual = path(["yes", "no", "no", "yes"])
    deltas = actual.alternate_deltas()
    controls = [path(q).policy().strength(x) for q in product(["yes", "no"], repeat=4)]
    for i, h in enumerate(x):
        info = reach(h, b[i], d[i], actual.policy(), deltas)
        np.testing.assert_allclose(
            [info["min_strength"], info["max_strength"]],
            [np.min(controls, axis=0)[i], np.max(controls, axis=0)[i]],
            atol=1e-10,
        )


def test_explain_range_is_private_and_uses_one_read(tmp_path):
    reads = []
    m = trained(reader=lambda p: reads.append(p) or read(p))
    m.discover(POOL, review=answer)
    p = "east 110 100"
    reads.clear()
    r = m.explain(p)
    assert r["review_range"]["answer_can_change"] and reads == [p]
    assert not m.explain("north 33 20")["review_range"]["answer_can_change"]
    assert m.qualify(fresh())["passed"]
    serving = tmp_path / "serving"
    plain = create().restore(serving, sha256=m.save(serving, serving=True))
    assert "review_range" not in plain.explain(p)
    m.undo()
    assert "review_range" not in m.explain(p)
