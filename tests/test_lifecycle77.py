"""History semantics and independent admission. No model download or hardware dependency."""

from dataclasses import replace
from types import SimpleNamespace
import pytest
import numpy as np
from origami import (
    LifecycleIntent,
    LifecycleReceiver,
    LifecycleReview,
    MemoryLifecycle,
    LifecycleSkills,
    EvidenceSkill,
)
from origami.evolve import lifecycle77 as lib

A, B = " home", " store"


def allow(*args):
    return True


def log(subject="Ada", **kwargs):
    return MemoryLifecycle(
        scope="ship",
        subject=subject,
        labels=(A, B),
        authorize=kwargs.pop("authorize", allow),
        **kwargs,
    )


def draft(m, kind="once", label=A, order=0, priority=1, event="x", text="sample"):
    return m.draft(
        LifecycleIntent(kind, label),
        event=event,
        order=order,
        priority=priority,
        message=text,
    )


def add(m, *a, **kw):
    c = draft(m, *a, **kw)
    assert m.admit(c, verify=allow)
    return c


def test_conflicting_overlays_expire_into_new_default():
    m = log()
    add(m, "twice", A, event="a")
    add(m, "once", B, event="b")
    assert m.resolve(0).sources == ("a", "b") and m.resolve(0).answer is None
    change = draft(m, "scheduled", B)
    preview = m.preview(change)
    assert [(t, b.answer, a.answer) for t, b, a in preview] == [
        (0, None, None),
        (1, A, A),
        (2, None, B),
    ]
    assert m.admit(change, verify=allow)
    assert m.resolve(0).action == "investigate"
    assert m.resolve(1).answer == A
    assert m.resolve(1, standing=True).answer == B
    assert m.resolve(2).answer == B


@pytest.mark.parametrize(
    "kind,ref,target", [("withdraw_first", "a", B), ("withdraw_last", "b", A)]
)
def test_targeted_withdrawal(kind, ref, target):
    m = log()
    add(m, "twice", A, event="a")
    add(m, "once", B, event="b")
    c = add(m, kind, None)
    assert c.reference == ref
    assert m.resolve(0).answer == target


def test_priority_does_not_fall_through():
    m = log()
    add(m, "twice", A, event="low")
    add(m, "once", B, priority=2, event="high")
    q = draft(m, "withdraw_last", None)
    assert q.intent.kind == "investigate" and not m.admit(q, verify=allow)
    assert m.resolve(0).answer == B
    assert m.resolve(1).answer == A


def test_equal_dates_and_reactivation():
    m = log()
    add(m, "permanent", A, event="0")
    add(m, "scheduled", B, 1, event="1")
    add(m, "permanent", A, 2, event="2")
    assert m.resolve(2).action == "investigate"
    add(m, "withdraw_default", None, 3, event="3")
    assert m.resolve(3).answer == B
    add(m, "withdraw_default", None, 4, event="4")
    assert m.resolve(4).sources == ("0",)
    add(m, "withdraw_default", None, 5, event="5")
    assert m.resolve(5).action == "recall"


def test_discard_unstarted_and_expired():
    m = log()
    add(m, "scheduled", A)
    add(m, "withdraw_default", None, event="kill")
    assert m.resolve(2).action == "recall"
    add(m, "once", B, event="late")
    assert (
        draft(m, "withdraw_last", None, 1, event="remove").intent.kind == "investigate"
    )


def test_stale_parent_replay_and_cap():
    m = log(limit=1)
    change = draft(m)
    add(m, event="y")
    with pytest.raises(ValueError):
        m.admit(change, verify=allow)
    with pytest.raises(ValueError):
        draft(m, event="y")
    with pytest.raises(ValueError):
        m.admit(draft(m), verify=allow)


def test_disallow_foreign_or_forged_reference():
    m = log()
    with pytest.raises(ValueError):
        m.admit(draft(log("Bob")), verify=allow)
    with pytest.raises(ValueError):
        m.admit(replace(draft(m), reference="fake"), verify=allow)
    with pytest.raises(ValueError):
        draft(m, label="third")
    with pytest.raises(ValueError):
        draft(m, order=True)
    with pytest.raises(ValueError):
        draft(m, priority=256)
    with pytest.raises(PermissionError):
        draft(log(authorize=lambda *_: 1))
    for value in [1, None, False]:
        assert not m.admit(draft(m), verify=lambda _: value)
    assert m.resolve(1).action == "recall"


def test_mutating_verifier_cannot_admit_stale_change():
    m = log()

    def mutate(c):
        add(m, "once", B, event="b")
        return True

    with pytest.raises(ValueError):
        m.admit(draft(m), verify=mutate)
    assert m.resolve(0).answer == B


def test_verified_snapshot(tmp_path):
    m = log()
    add(m, "twice", B)
    add(m, "permanent", A, event="y")
    add(m, "withdraw_first", None, event="z")
    f = tmp_path / "history.json"
    digest = m.save(f)
    for other, version in (
        (log("Bob"), m.version),
        (log(), "old"),
        (log(limit=1), m.version),
    ):
        with pytest.raises(ValueError):
            other.load(f, sha256=digest, version=version)
        assert other.resolve(0).action == "recall"
    restored = log()
    restored.load(f, sha256=digest, version=m.version)
    assert restored.resolve(0) == m.resolve(0) and restored.version == m.version
    with pytest.raises(ValueError):
        restored.load(f, sha256=digest, version=m.version)
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(ValueError):
        log().load(f, sha256=digest, version=m.version)


def test_hold_after_denial_and_authenticated_retry():
    m = log()
    add(m, "permanent", B, event="b")
    review = LifecycleReview(m)
    wrong = draft(m, "usual", None, 1)
    assert review.submit(wrong, verify=lambda _: False).action == "investigate"
    assert review.pending == wrong
    assert review.resolve(8).answer is None
    with pytest.raises(ValueError):
        review.submit(draft(m, order=2), verify=allow)
    accepted = review.submit(draft(m, "permanent", A, 1), verify=allow)
    assert accepted.answer == A and review.pending is None
    assert review.resolve(8).answer == A
    with pytest.raises(ValueError):
        review.resolve(0)


def test_hold_on_verifier_failure():
    m = log()
    review = LifecycleReview(m)

    def fail(_):
        raise ArithmeticError()

    with pytest.raises(ArithmeticError):
        review.submit(draft(m), verify=fail)
    assert review.resolve(4).action == "investigate"
    assert review.submit(draft(m, "preserve", None), verify=allow).action == "preserve"
    with pytest.raises(ValueError):
        review.submit(draft(m), verify=allow)
    add(m, event="out-of-band")
    with pytest.raises(RuntimeError):
        review.resolve(5)


def test_future_does_not_leak():
    m = log()
    add(m, "scheduled", B, 4)
    assert m.resolve(4).action == "recall"
    assert m.resolve(5).answer == B
    with pytest.raises(ValueError):
        m.resolve(3)
    with pytest.raises(ValueError):
        draft(m, "once", A, 3, event="old")


def receiver():
    skill = object.__new__(EvidenceSkill)
    skill._net = SimpleNamespace(
        tok=SimpleNamespace(encode=lambda q, **kw: list(q.encode()))
    )
    skill._approved = "old"
    skill._binding = "model"
    skill.labels = (A, B)
    skill._axis = np.array([1.0, 0.0], np.float32)
    skill._active = np.zeros(2, np.float32)
    skill._size = 100.0
    skill._norm = 1.0
    skill._block = SimpleNamespace(A=np.zeros((1, 2)))
    return LifecycleReceiver(skill, scope="ship", terms=[("home", "store")])


def test_native_disallows_unapproved_current_label():
    m = log()
    r = receiver()
    versions = LifecycleSkills(m, r, authorize=allow)
    add(m, "permanent", A)
    assert versions.predict(order=0, render=None)["action"] == "investigate"
    blocked = versions.learn(
        order=0, verify=lambda *a: 1, render=None, checks=None, protected=None
    )
    assert not blocked["retained"]
    add(m, "once", B, event="b")
    assert versions.predict(order=0, render=None)["answer"] == B
    add(m, "once", A, event="a")
    assert versions.predict(order=0, render=None)["action"] == "investigate"


@pytest.mark.parametrize("base_norm", [100.0, 1000.0])
def test_save_and_reactivate_two_versions(tmp_path, base_norm):
    pytest.importorskip("safetensors.numpy")
    m = log()
    r = receiver()
    s = r._encoder._skill

    def native(prompts, vector=None, capture=False, **kw):
        x = np.array([[0.0, 1.0] if q == "guard" else [1.0, 1.0] for q in prompts])
        gap = -1.0 + x @ (np.zeros(2) if vector is None else vector)
        rows = [
            dict(answer=A if g > 0 else B, gap=float(g), top_id=int(g > 0)) for g in gap
        ]
        return (x, np.tile([-1.0, 1.0], (len(x), 1)), rows) if capture else rows

    s._size = base_norm
    s._run = native
    v = LifecycleSkills(m, r, authorize=allow)
    files = []
    for i, label in enumerate([A, B]):
        event = str(i)
        add(m, "permanent", label, i, event=event)
        report = v.learn(
            order=i,
            verify=allow,
            render=lambda k: ["a", "b"],
            checks=["c"],
            protected=["guard"],
        )
        if i == 1 and base_norm == 100.0:
            assert not report["retained"] and report["reason"] == "weight limit"
            assert v.predict(order=i, render=lambda k: ["q"])["action"] == "investigate"
            assert s.receipt == "old"
            return
        assert report["retained"] and s.receipt == "old"
        file = tmp_path / (event + ".safetensors")
        files.append((file, v.save(file, event=event)))
    restored = LifecycleSkills(m, r, authorize=allow)
    with pytest.raises(ValueError):
        restored.load(files[0][0], event="1", sha256=files[0][1])
    for j, (file, digest) in enumerate(files):
        restored.load(file, event=str(j), sha256=digest)

    def read(i):
        return restored.predict(order=i, render=lambda name: ["q"])["reads"][0][
            "answer"
        ]

    assert read(1) == B
    add(m, "withdraw_default", None, 2, event="w")
    assert read(2) == A
    add(m, "withdraw_default", None, 3, event="ww")
    assert read(3) == B


def test_receiver_symmetry_and_reload(tmp_path):
    pytest.importorskip("safetensors.numpy")
    r = receiver()
    rng = np.random.default_rng(77)
    x = rng.normal(size=(28, 10)).astype(np.float32)
    words = np.zeros((14, 4096), np.float32)
    roles = np.zeros((14, 2048), np.float32)
    r._w = lib._fit_readout(x, words, roles, np.arange(14), 1.0, 2.0, r._book)
    r._settings = (1.0, 0.06)
    a, b, c = lib._signals(r._w, x, words, roles, r._book)
    ax, bx, cx = lib._signals(r._w, np.roll(x, 14, axis=0), words, -roles, r._book)
    np.testing.assert_allclose(a, ax)
    np.testing.assert_allclose(b, bx)
    np.testing.assert_allclose(c, -cx)
    path = tmp_path / "readout.safetensors"
    digest = r.save(path)
    fresh = receiver()
    fresh.load(path, sha256=digest)
    np.testing.assert_array_equal(fresh._w[2], r._w[2])
    with pytest.raises(ValueError):
        fresh.load(path, sha256="wrong")


def test_reject_bad_fit_and_missing_head():
    r = receiver()
    items = dict(zip(map(str, range(14)), lib._vocabulary((A, B))))
    with pytest.raises(ValueError):
        r.fit(items, checks=items, verify=lambda *_: 1)
    with pytest.raises(RuntimeError):
        r.plan(["q"])
    assert len({tuple(row) for row in r._book}) == 10
