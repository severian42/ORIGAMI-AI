"""Counterfactual teaching, conservative routing and skill isolation."""

from types import SimpleNamespace
import numpy as np
import pytest
from origami import ApplicabilityRouter, EvidenceSkill, InquiryRequest
from origami.evolve.applicability75 import (
    _exchange,
    _roles,
    _classify,
    _describe,
    _dispatch,
    _views,
    _names,
    _train,
    _raw,
)

TERMS = [("home", "store"), ("house", "shop")]
LABELS = (" home", " store")


@pytest.mark.parametrize(
    "terms",
    [
        [],
        [("red", "red")],
        [("red", "blue"), ("blue", "black")],
        [("Home", "store")],
        [("", "store")],
    ],
)
def test_invalid_lexicon(terms):
    with pytest.raises(ValueError):
        _exchange(terms)


def test_exchange_and_role_antisymmetry():
    swap = _exchange(TERMS)
    texts = [
        "Home now, not the store.",
        "STORE not house!",
        "shopping at home",
        "homeowner",
        "Wait.",
    ]
    paired = [swap(q) for q in texts]
    assert paired[0] == "Store now, not the home." and paired[-2] == "homeowner"
    assert [swap(q) for q in paired] == texts
    assert np.allclose(_roles(texts, swap), -_roles(paired, swap))


def test_invariant_action_and_changed_sign():
    rng = np.random.default_rng(753)
    x = rng.normal(size=(24, 20)).astype(np.float32)
    roles = rng.normal(size=(12, 20)).astype(np.float32)
    weights = _train(x, np.arange(12) % 6, 0.5, roles)
    a, b = _raw(weights, x, roles)
    c, d = _raw(weights, np.roll(x, 12, axis=0), -roles)
    np.testing.assert_allclose(a, c)
    np.testing.assert_allclose(b, -d)
    assert np.isfinite(a).all()


def test_weak_or_ambiguous_signals_defer():
    x = np.eye(5)[[4, 4, 4, 2, 3, 0]]
    x[-1, -1] = 1
    raw, safe, gap = _classify(x, np.array([0, 1, -1, 0, 0, 0]), 0.0, 0.0)
    assert safe.tolist() == [2, 4, 5, 2, 3, 2]
    assert gap[-1] == 0


def test_outcome_profiles_explain_decisions():
    for i, expected in enumerate(_names(LABELS)):
        p = _describe(i, i, 0.5, 0.9, LABELS)
        for j, k in enumerate(LABELS):
            assert _dispatch(p, k, LABELS)["answer"] == (
                expected[j] if i not in (2, 3) else None
            )
    assert (
        _dispatch(_describe(0, 0, 1.0, 1.0, LABELS), None, LABELS)["action"]
        == "investigate"
    )


def controller():
    skill = object.__new__(EvidenceSkill)
    skill._net = SimpleNamespace(
        tok=SimpleNamespace(encode=lambda q, **kw: list(q.encode()))
    )
    skill._approved = "stamp"
    skill._axis = np.ones(4)
    skill._binding = "id"
    skill.labels = LABELS
    return ApplicabilityRouter(skill, scope="current", terms=TERMS)


def test_foreign_or_empty_supervision_blocked():
    r = controller()
    pairs = dict(zip("abcde", _names(LABELS)))
    with pytest.raises(ValueError):
        r.fit(pairs, checks=pairs, verify=lambda *a: 1)
    with pytest.raises(ValueError):
        r.fit(pairs, checks=pairs, verify=lambda *a: True, ridge=np.nan)
    with pytest.raises(ValueError):
        r._targets(dict.fromkeys("abcde", LABELS), lambda *a: True)
    with pytest.raises(ValueError):
        r._encode(["home", "store"], set())
    with pytest.raises(RuntimeError):
        r.plan(["Test"])


def call(r, **kw):
    options = dict(
        subject="Jane",
        scope="current",
        authorize=lambda *a: True,
        render=lambda k: [k, k + "?"],
    )
    options.update(kw)
    return r.decide("incoming", **options)


def test_no_measurement_without_scope():
    r = controller()
    r.plan = lambda *a: pytest.fail("unexpected measurement")
    assert call(r, scope="previous")["answer"] is None
    assert call(r, authorize=lambda *a: 1)["action"] == "preserve"
    with pytest.raises(ValueError):
        call(r, ask=lambda q: None)


def test_no_override_or_preserve_can_read_a_preference():
    r = controller()
    r._skill.recall = lambda *a, **k: pytest.fail("preference was activated")
    for i in [3, 4, 5]:
        r.plan = lambda *a: [_describe(i, i, 0.2, 0.9, LABELS)]
        actual = call(r, ask=lambda q: pytest.fail("question"), verify=lambda *a: True)
        assert not actual["reads"] and actual["answer"] == [None, *LABELS][i - 3]


def test_review_is_single_use_and_cannot_teach_the_default():
    r = controller()
    r.plan = lambda *a: [_describe(0, 0, 0.4, 0.5, LABELS)]
    r._skill.recall = lambda *a, **kw: dict(answer=None, reads=[])
    seen = []

    def ask(q):
        seen.append(q)
        assert isinstance(q, InquiryRequest) and q.reason == "unresolved default"
        return LABELS[1]

    assert call(r, ask=ask, verify=lambda *a: False)["answer"] is None
    assert call(r, ask=ask, verify=lambda *a: 1)["answer"] is None
    assert call(r, ask=ask, verify=lambda *a: True)["answer"] == LABELS[1]
    assert len(seen) == 3 and r._skill.receipt == "stamp"
    with pytest.raises(ValueError):
        call(r, ask=lambda q: "other", verify=lambda *a: True)

    def changed(q):
        r._skill._approved = "changed"
        return LABELS[0]

    with pytest.raises(RuntimeError):
        call(r, ask=changed, verify=lambda *a: True)


def test_transactional_fit_and_numeric_artifact(tmp_path):
    pytest.importorskip("safetensors")
    r = controller()
    pairs = _names(LABELS)
    train = dict(zip("abcdef", pairs))
    checks = dict(zip("ghijkl", pairs))
    x = np.random.default_rng(9).normal(size=(12, 20)).astype(np.float32)
    r._encode = lambda *a: x
    args = dict(checks=checks, verify=lambda *a: True, tune=True)
    gate = r.fit(train, **args)
    assert gate["retained"]
    path = tmp_path / "router.safetensors"
    digest = r.save(path)
    original = r.plan(list(train))
    with pytest.raises(FileExistsError):
        r.save(path)
    with pytest.raises(ValueError):
        r.load(path, sha256="0" * 64)
    assert not r.fit(
        train,
        checks=dict(zip("ghijkl", pairs[::-1])),
        verify=lambda *a: True,
        min_accuracy=1,
    )["retained"]
    assert r.plan(list(train)) == original
    r.rollback()
    with pytest.raises(RuntimeError):
        r.plan(list(train))
    r.load(path, sha256=digest)
    assert r.plan(list(train)) == original
    mismatch = ApplicabilityRouter(r._skill, scope="another", terms=TERMS)
    with pytest.raises(ValueError):
        mismatch.load(path, sha256=digest)


def test_torch_capture_leaves_base_intact(tmp_path):
    from test_generative import tiny

    with EvidenceSkill(
        tiny(tmp_path), labels=("red", "blue"), backend="hf", device="cpu"
    ) as m:
        r = ApplicabilityRouter(m, scope="test", terms=[("red", "blue")])
        p = ["red 1", "blue 2"]
        before = m.predict(p)
        x = r._encode(p)
        assert x.shape == (4, 160)
        assert m.predict(p) == before and m.receipt is None
