"""Scope, time, anti-replay contracts and interference controls. No model downloads."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from origami import TemporalReceiver, TemporalProposal, EvidenceSkill
from origami.evolve import temporal76 as core

LABELS = (" home", " store")


def fake():
    s = object.__new__(EvidenceSkill)
    s.labels = LABELS
    s._axis = np.array([1.0, 0.0], np.float32)
    s._binding = "basis"
    s._net = SimpleNamespace(
        tok=SimpleNamespace(encode=lambda q, **kw: list(q.encode()))
    )
    s._approved = "old"
    s._active = np.zeros(2, np.float32)
    s._size = 100.0
    s._norm = 1.0
    s._block = SimpleNamespace(A=np.zeros((1, 2)))
    return TemporalReceiver(s, scope="orders", terms=[("home", "store")])


def proposal(kind="permanent"):
    return TemporalProposal(
        "orders",
        "A",
        7,
        "event",
        "old",
        "hash",
        kind,
        LABELS[0] if kind in core.KINDS[:4] else None,
        0.6,
    )


def allow(*a):
    return True


def options():
    return dict(
        order=7,
        authorize=allow,
        current=allow,
        verify=allow,
        render=lambda s: ["a", "b"],
        checks=["c"],
        protected=["guard"],
    )


@pytest.mark.parametrize(
    "kind,plan",
    list(zip(core.KINDS, ["ouu", "oou", "rrr", "urr", "uuu", "iii", "ppp"])),
)
def test_paths(kind, plan):
    p = proposal(kind)
    assert "".join(p.at(i)[0] for i in (7, 8, 900)) == plan
    with pytest.raises(ValueError):
        p.at(6)
    with pytest.raises(ValueError):
        p.at(True)


def test_verified_horizons():
    r = fake()
    rows = {str(i): pair for i, pair in enumerate(core._profiles(LABELS))}
    assert len(set(rows.values())) == 11
    calls = []

    def check(*args):
        calls.append(args)
        return True

    assert r._targets(rows, check).tolist() == list(range(11))
    assert len(calls) == 66
    with pytest.raises(ValueError):
        r._targets(rows, lambda *a: 1)
    with pytest.raises(ValueError):
        r._targets(rows, lambda q, i, *a: i < 2)
    with pytest.raises(ValueError):
        r._targets(dict(list(rows.items())[:8]), check)
    with pytest.raises(ValueError):
        r._targets({**rows, "x": (LABELS,)}, check)
    with pytest.raises(RuntimeError):
        r.plan(["not fitted"])


def test_symmetric_geometry():
    rng = np.random.default_rng(761)
    x = rng.normal(size=(22, 10)).astype(np.float32)
    words = rng.normal(size=(11, 6)).astype(np.float32)
    roles = rng.normal(size=(11, 8)).astype(np.float32)
    w = core._learn(x, words, roles, np.arange(11), 1.0, 2.0)
    a, b, c = core._read(w, x, words, roles)
    ax, bx, cx = core._read(w, np.roll(x, 11, axis=0), words, -roles)
    np.testing.assert_allclose(a, ax)
    np.testing.assert_allclose(b, bx)
    np.testing.assert_allclose(c, -cx)
    assert core._decide(np.eye(7), np.zeros((7, 7)), np.zeros(7), 0.0, 0.0)[
        0
    ].tolist() == [9, 9, 9, 9, 8, 9, 10]


def test_no_measurement_without_permission():
    r = fake()
    r.plan = lambda *a: pytest.fail("unauthorized")
    for scope, authorize in [("other", allow), ("orders", lambda *a: 1)]:
        with pytest.raises(PermissionError):
            r.propose(
                "x", scope=scope, subject="A", event="e", order=1, authorize=authorize
            )


def test_expiry_recalls_instead_of_writing():
    r = fake()
    r._skill.recall = lambda name, **kw: dict(action="recall", answer=LABELS[1])
    opts = dict(authorize=allow, current=allow, render=None)
    assert r.resolve(proposal("once"), order=7, **opts)["answer"] == LABELS[0]
    assert r.resolve(proposal("once"), order=8, **opts)["answer"] == LABELS[1]
    assert r.resolve(proposal(), order=7, **opts) == dict(action="verify", answer=None)
    assert r.resolve(proposal("scheduled"), order=7, **opts)["answer"] == LABELS[1]
    for kind in core.KINDS[5:]:
        assert r.resolve(proposal(kind), order=7, **opts)["answer"] is None


@pytest.mark.parametrize(
    "kind", ["once", "twice", "usual", "investigate", "preserve", "scheduled"]
)
def test_ineligible_cannot_train(kind):
    r = fake()
    opts = options()
    opts["verify"] = lambda *a: pytest.fail("ineligible")
    assert not r.revise(proposal(kind), **opts)["retained"]
    assert r._skill.receipt == "old"


def test_invalid_and_stale():
    r = fake()
    p = proposal()
    for bad in [
        replace(p, parent="x"),
        replace(p, scope="x"),
        replace(p, target="unknown"),
    ]:
        with pytest.raises(ValueError):
            r.revise(bad, **options())
    with pytest.raises(ValueError):
        r.revise(p, **{**options(), "current": lambda *a: False})
    with pytest.raises(PermissionError):
        r.revise(p, **{**options(), "authorize": lambda *a: False})
    for result in (1, False, None):
        assert not r.revise(p, **{**options(), "verify": lambda *a: result})["retained"]
    with pytest.raises(ValueError):
        r.revise(p, **{**options(), "protected": []})
    assert r._skill.receipt == "old"


def test_projected_gain_and_strict_veto():
    r = fake()

    def native(prompts, vector=None, capture=False, **kw):
        rows = []
        x = []
        for k in prompts:
            v = np.array([0.0, 1.0]) if k == "guard" else np.array([1.0, 1.0])
            x.append(v)
            gap = -1.0 + (0.0 if vector is None else v @ vector)
            rows.append(
                dict(answer=LABELS[int(gap < 0)], gap=float(gap), top_id=int(gap > 0))
            )
        return (
            (np.stack(x), np.tile([-1.0, 1.0], (len(x), 1)), rows) if capture else rows
        )

    r._skill._run = native
    p = proposal()
    failed = r.revise(p, project=False, **options())
    assert (
        not failed["retained"] and failed["changed"] == 1 and r._skill.receipt == "old"
    )
    success = r.revise(p, **options())
    assert (
        success["retained"]
        and success["guard_shift"] < 1.0e-6
        and r._skill.receipt != "old"
    )
    with pytest.raises(ValueError):
        r.revise(p, **options())


def test_numeric_head_roundtrip(tmp_path):
    pytest.importorskip("safetensors.numpy")
    r = fake()
    path = tmp_path / "temporal.safetensors"
    with pytest.raises(ValueError):
        r.save(path)
    x = np.random.default_rng(76).normal(size=(22, 10)).astype(np.float32)
    w = np.zeros((11, 4096), np.float32)
    z = np.zeros((11, 2048), np.float32)
    r._weights = core._learn(x, w, z, np.arange(11), 1.0, 2.0)
    r._settings = (0.75, 0.08)
    digest = r.save(path)
    again = fake()
    again.load(path, sha256=digest)
    for a, b in zip(
        core._read(r._weights, x, w, z), core._read(again._weights, x, w, z)
    ):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        again.load(path, sha256="x")
    again._encoder._binding = "different"
    with pytest.raises(ValueError):
        again.load(path, sha256=digest)


def branches():
    from origami import TemporalBranches

    r = fake()

    def edit(*args, **kwargs):
        r._skill._active = np.ones(2, np.float32)
        r._skill._approved = "a" * 64
        return dict(retained=True)

    r.revise = edit
    r._skill._run = lambda prompts, v, **kw: v.tolist()
    b = TemporalBranches(r, authorize=allow, limit=1)
    return r, b


def edit(b, p, **kw):
    opts = {**options(), **kw}
    del opts["authorize"]
    return b.revise(p, **opts)


def test_branch_pin_expiry_and_budget():
    r, b = branches()
    assert edit(b, proposal())["retained"]
    assert r._skill.receipt == "old"
    assert b.predict("A", order=10, render=lambda k: [k]) == [1, 1]
    assert b.predict("B", order=10, render=lambda k: [k]) == [0, 0]
    with pytest.raises(ValueError):
        b.predict("A", order=6, render=lambda k: [k])
    with pytest.raises(ValueError):
        edit(b, proposal())
    with pytest.raises(ValueError):
        edit(b, replace(proposal(), subject="B"))
    with pytest.raises(ValueError):
        b.rollback("A", order=10, receipt="bad")
    b.rollback("A", order=10, receipt="a" * 64)
    assert b.predict("A", order=10, render=lambda k: [k]) == [0, 0]
    r._skill.rollback()
    with pytest.raises(RuntimeError):
        b.predict("A", order=10, render=lambda k: [k])


def test_branch_failure_restores_parent():
    r, b = branches()

    def fail(*a, **kw):
        r._skill._active = np.ones(2)
        r._skill._approved = "other"
        raise ArithmeticError()

    r.revise = fail
    with pytest.raises(ArithmeticError):
        edit(b, proposal())
    assert r._skill.receipt == "old" and not b._branches and not b._busy
    assert b.predict("A", order=9, render=lambda k: [k]) == [0, 0]
    assert not edit(b, proposal("twice"))["retained"]


def test_branch_artifact_is_bound(tmp_path):
    pytest.importorskip("safetensors.numpy")
    _, b = branches()
    edit(b, proposal())
    f = tmp_path / "branch.safetensors"
    d = b.save(f, subject="A", order=7)
    _, fresh = branches()
    for k, t, digest in [("B", 7, d), ("A", 8, d), ("A", 7, "wrong")]:
        with pytest.raises(ValueError):
            fresh.load(f, subject=k, order=t, sha256=digest)
    assert fresh.load(f, subject="A", order=7, sha256=d) == "a" * 64
    with pytest.raises(ValueError):
        fresh.load(f, subject="A", order=7, sha256=d)
    assert fresh.predict("A", order=9, render=lambda k: [k]) == [1, 1]
