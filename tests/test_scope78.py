"""Support identification, learning, admission and request isolation on a tiny receiver."""

from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
from origami import (
    ScopeRouter,
    ScopeBank,
    ScopeDecision,
    discover_scope,
    scope_worlds,
    EvidenceSkill,
    MemoryLifecycle,
    LifecycleReceiver,
    LifecycleReview,
    LifecycleSkills,
    LifecycleIntent,
)
from origami.evolve import scope78 as lib

KEYS = ("delivery", "repair")
A, B = " home", " store"


def yes(*a):
    return True


def test_all_two_bit_functions():
    worlds = scope_worlds(KEYS)
    choices = {}
    for values in product([False, True], repeat=4):
        d = discover_scope(KEYS, dict(zip(worlds, values)))
        choices[d] = choices.get(d, 0) + 1
    assert choices == {ScopeDecision("activate", (k,)): 1 for k in KEYS} | {
        ScopeDecision("preserve", ()): 2,
        ScopeDecision("investigate", ()): 11,
        ScopeDecision("compare", KEYS): 1,
    }
    assert discover_scope(KEYS, {}).action == "investigate"
    assert discover_scope(KEYS, dict.fromkeys(worlds)).action == "investigate"


@pytest.mark.parametrize("keys", [["a"], ["a", "A"], ["a", " b"], list("abcdefg")])
def test_registry(keys):
    with pytest.raises(ValueError):
        scope_worlds(keys)


def test_high_order_and_invalid():
    k = tuple("abcdef")
    assert len(scope_worlds(k)) == 64
    assert discover_scope(k, {w: w[1] == w[5] for w in scope_worlds(k)}).relations == (
        "b",
        "f",
    )
    assert (
        discover_scope(k, {w: all(w[:3]) for w in scope_worlds(k)}).action
        == "investigate"
    )
    with pytest.raises(ValueError):
        discover_scope(KEYS, {(1, 0): False})
    with pytest.raises(ValueError):
        discover_scope(KEYS, {(False, True): 0})


@pytest.fixture
def router():
    m = object.__new__(EvidenceSkill)
    m._axis = np.ones(2)
    m.labels = (A, B)
    m._binding = "p"
    m._approved = "base"
    m._active = "initial"
    m._net = SimpleNamespace(
        tok=SimpleNamespace(encode=lambda text, **kw: list(text.encode()))
    )

    def load(path, *, sha256):
        m._active = path
        m._approved = sha256

    m.load = load
    m._run = lambda prompts, v, seen: [
        dict(answer=A if v == "first" else B, gap=2.0) for q in prompts
    ]
    return ScopeRouter(m, relations=KEYS)


def dataset(prefix):
    return {
        f"{i} {prefix}": {w: y for w, y in zip(scope_worlds(KEYS), values)}
        for i, values in enumerate(
            [
                (True,) * 4,
                (None,) * 4,
                (False, False, True, True),
                (False, True, False, True),
                (True, False, False, True),
            ]
        )
    }


def test_fit_restore_and_failed_refit(router, monkeypatch, tmp_path):
    train, dev = dataset("learn"), dataset("verify")
    monkeypatch.setattr(
        lib,
        "_features",
        lambda m, qs: np.array([np.eye(10)[int(q[0])] for q in qs], np.float32),
    )
    with pytest.raises(ValueError):
        router.fit(train, checks=train, verify=yes)
    with pytest.raises(ValueError):
        router.fit(train, checks=dev, verify=lambda *_: 1)
    with pytest.raises(ValueError):
        router.fit(dict(list(train.items())[:-1]), checks=dev, verify=yes)
    assert router.fit(train, checks=dev, verify=yes)["retained"]
    out = router.plan(list(dev))
    assert [p.action for p in out] == [
        "preserve",
        "investigate",
        "activate",
        "activate",
        "compare",
    ]
    rotated = dict(zip(dev, list(train.values())[1:] + list(train.values())[:1]))
    assert not router.fit(train, checks=rotated, verify=yes)["retained"]
    assert router.plan(list(dev)) == out
    pytest.importorskip("safetensors")
    file = tmp_path / "head.safetensors"
    digest = router.save(file)
    with pytest.raises(ValueError):
        ScopeRouter(router._skill, relations=KEYS[::-1]).load(file, sha256=digest)
    with pytest.raises(ValueError):
        router.load(file, sha256="wrong")
    other = ScopeRouter(router._skill, relations=KEYS)
    other.load(file, sha256=digest)
    assert other.plan(list(dev)) == out


def probe(who):
    return [who + " one", who + " two"]


def bank(router, allow=yes):
    b = ScopeBank(router, authorize=allow)
    b.attach(KEYS[0], "first", sha256="a", render=probe)
    b.attach(KEYS[1], "second", sha256="b", render=probe)
    return b


def test_rollback_and_pin(router):
    b = ScopeBank(router, authorize=yes)
    b.attach(KEYS[0], "first", sha256="a", render=probe)
    with pytest.raises(ValueError):
        b.attach(KEYS[1], "first", sha256="a", render=probe)
    with pytest.raises(ValueError):
        b.attach(KEYS[0], "first", sha256="b", render=probe)
    assert router._skill._active == "initial" and router._skill.receipt == "base"
    router.plan = lambda q: [ScopeDecision("compare", KEYS, 1.0)]
    assert b.answer("q", subject="Sam")["reason"] == "unavailable"


def test_pair_and_nonleak(router):
    router.plan = lambda q: [ScopeDecision("compare", KEYS, 1.0)]
    b = bank(router)
    assert b.answer("q", subject="Sam")["answer"] is False
    calls = []
    router._skill._run = lambda *a, **kw: calls.append(a)
    b = bank(router, lambda s, k, v: k != KEYS[1])
    with pytest.raises(PermissionError):
        b.answer("q", subject="Sam")
    assert not calls


def test_repeat_auth(router):
    router.plan = lambda q: [ScopeDecision("activate", KEYS[:1], 1.0)]
    valid = [True]
    b = bank(router, lambda *a: valid[0])

    def read(*a, **kw):
        valid[0] = False
        return [dict(answer=A, gap=2.0)] * 2

    router._skill._run = read
    with pytest.raises(PermissionError):
        b.answer("q", subject="Sam")
    assert not b._busy


@pytest.mark.parametrize("action", ["preserve", "investigate"])
def test_no_read(router, action):
    router.plan = lambda q: [ScopeDecision(action, (), 1.0)]
    router._skill._run = lambda *a, **kw: pytest.fail("read")
    r = bank(router).answer("q", subject="Sam")
    assert r["answer"] is None and r["action"] == action and not r["reads"]


def test_guard(router):
    b = bank(router)
    router.plan = lambda q: [
        ScopeDecision("activate", (KEYS[int("." not in q[0])],), 1.0)
    ]
    assert (
        b.answer("Other. Where?", subject="Sam", guarded=True)["reason"]
        == "unstable scope"
    )
    assert b.answer("Other. Where?", subject="Sam")["answer"] == A
    assert b.answer("Where?", subject="Sam", guarded=True)["answer"] == B
    router.plan = lambda q: [ScopeDecision("activate", KEYS[:1], 0.05)]
    assert b.answer("Where?", subject="Sam", guarded=True)["reason"] == "weak scope"
    with pytest.raises(ValueError):
        b.answer("Where?", subject="Sam", guarded=1)


@pytest.mark.parametrize(
    "label,gap", [(B, 2.0), (A, 0.0), (A, 0.99), (A, float("nan"))]
)
def test_read_abstain(router, label, gap):
    router.plan = lambda q: [ScopeDecision("activate", KEYS[:1], 1.0)]
    router._skill._run = lambda *a, **kw: [
        dict(answer=A, gap=3.0),
        dict(answer=label, gap=gap),
    ]
    assert bank(router).answer("q", subject="Sam")["answer"] is None


def test_live_override_and_pending(router):
    router.plan = lambda q: [ScopeDecision("activate", KEYS[:1], 1.0)]
    h = MemoryLifecycle(scope=KEYS[0], subject="Sam", labels=(A, B), authorize=yes)
    r = LifecycleReceiver(router._skill, scope=h.scope, terms=[("home", "store")])
    versions = LifecycleSkills(h, r, authorize=yes)
    review = LifecycleReview(h)

    def submit(e, allow):
        d = h.draft(
            LifecycleIntent("once", A), event=e, order=0, priority=1, message="home"
        )
        review.submit(d, verify=lambda *a: allow)

    b = ScopeBank(router, authorize=yes)
    with pytest.raises(ValueError):
        b.attach_history(KEYS[1], versions, review=review, render=probe)
    b.attach_history(KEYS[0], versions, review=review, render=probe)
    submit("a", True)
    assert b.answer("q", subject="Sam", order=0)["action"] == "investigate"
    b = ScopeBank(router, authorize=yes).attach_history(
        KEYS[0], versions, review=review, render=probe
    )
    with pytest.raises(PermissionError):
        b.answer("q", subject="Tim", order=0)
    assert b.answer("q", subject="Sam", order=0)["answer"] == A
    submit("b", False)
    assert b.answer("q", subject="Sam", order=0)["reason"] == "pending or conflicting"


def test_reentry(router):
    b = bank(router)
    router.plan = lambda q: b.answer("q", subject="Sam")
    with pytest.raises(RuntimeError):
        b.answer("q", subject="Sam")
    assert not b._busy
