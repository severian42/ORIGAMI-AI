"""Operational invariants of Evolve 7.2. No release dependency on model downloads."""

import numpy as np
import pytest
from origami import ConceptGrounder, LatentComposer, RelationalOperator
from origami.evolve.ground72 import (
    _inverse,
    _diagnose,
    _table,
    _case,
    _verified_groups,
    _complete,
    _Gate,
    _choose,
    _confirm,
    _screen,
    _agreement,
    _choice,
    _Bank,
)
from origami.evolve.operator71 import _fit, _predict


def test_unobserved_coordinate_and_conditional_inverse():
    x, z = [
        np.outer(np.tile(t.ravel(), 10), [1.0, 0.0, 0.0])
        for t in np.meshgrid([-1.0, 1.0], [-1.0, 1.0])
    ]
    f, _ = _fit(x, z, x * z, rank=1, ridge=1e-6)
    centroids = np.array([[0.45, 0.35, 0.1], [-0.45, 0.35, -0.1]])
    target = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    t = _table([(i, j, i ^ j) for i in range(2) for j in range(2)], (2, 2, 2))
    a, b, err = _inverse(f, t, centroids, centroids, target)
    assert err[-1] < err[0] * 0.05
    for v in [a, b]:
        np.testing.assert_allclose(v[:, 1:], centroids[:, 1:], atol=1e-7)
        assert np.max(np.linalg.norm(v - centroids, axis=1)) <= 0.65000001
    wrong = dict(f, aligned=np.ones(1))
    with pytest.raises(ValueError):
        _inverse(wrong, t, centroids, centroids, target)
    assert _choice(_predict(f, a, b) @ target.T).tolist() == [0, 0]


def test_minimal_masks_ties_and_indeterminacy():
    raw = np.zeros((16, 3))
    raw[:, 0] = 1
    for m in [2, 3, 6, 7, 10, 12, 15]:
        raw[m, 1] = 2
    assert _diagnose(raw, 0, 1) == dict(
        status="ambiguous", paths=[["left"], ["right", "operator"]]
    )
    assert _diagnose(raw, 2, 0)["paths"] == [["receiver"]]
    assert _diagnose(raw, 1, 1)["status"] == "preserve"
    assert _diagnose(raw, 0, 2)["status"] == "unresolved"
    assert _choice(np.ones((2, 2))).tolist() == [-1, -1]
    raw[2, 1] = 0
    assert _diagnose(raw, 0, 1)["paths"][0] == ["outcome", "left"]


def test_guard_places_strict_cut_above_harm_and_rolls_back():
    a = np.zeros(6, dtype=int)
    p = 1 - a
    h = np.array([0.91, 0.93, 0.96, 0.98, 0.99, -1])
    y = np.array([0, 0, 1, 1, 1, 1])
    g = _choose(a, p, h, y, 3)
    assert g.threshold == 0.93 and g.enabled
    assert _confirm(g, a, p, h, y, 3).enabled
    assert _screen(g, a, p, h).tolist() == [0, 0, 1, 1, 1, 0]
    y[2] = 0
    veto = _confirm(g, a, p, h, y, 3)
    assert not veto.enabled and not _screen(veto, a, p, h).any()
    assert not _choose(a, p, h, y, 3).enabled
    assert not _choose(a, p, h * 0, p, 3).enabled


def test_corroboration_is_unanimous_and_missing_evidence_vetoes():
    a = np.array([0, 1, 0, -1, 1])
    b = np.array([0, 1, 0, -1, 0])
    h = np.array([0.99, 0, -1, 1, 1])
    assert _agreement(a, [a, a, b], [h, h, h]).tolist() == [1, -1, -1, -1, -1]
    with pytest.raises(ValueError):
        _case("a", "b", {"r": "1", "s": "2"}, [("c", "d", {})] * 2)
    with pytest.raises(ValueError):
        _case("a", "b", {"r": "1", "s": "2"}, [("c", "d", {})])


def test_group_and_supervision_requirements():
    groups = [[[role + str(i) + t for t in "ab"] for i in range(2)] for role in "lro"]
    link = [
        (groups[0][i][0], groups[1][j][0], groups[2][i ^ j][0])
        for i in range(2)
        for j in range(2)
    ]
    ok = lambda *a: True
    _, rows = _verified_groups(groups, link, ok, ok)
    assert len(rows) == 4
    for eq, v in [(lambda *a: False, ok), (ok, lambda *a: 1)]:
        with pytest.raises(ValueError):
            _verified_groups(groups, link, eq, v)
    with pytest.raises(ValueError):
        _table(rows + [(0, 0, 1)], (2, 2, 2))
    with pytest.raises(ValueError):
        _table(rows, (2, 3, 2))
    with pytest.raises(ValueError):
        _table(rows, (2, 2, 3))
    with pytest.raises(ValueError):
        _Bank(np.eye(4), np.eye(4), [0, 1, 1, 1])
    y = _table(rows, (2, 2, 2))
    np.testing.assert_array_equal(y, _complete(y))


def test_lifecycle_calibration_and_fail_closed(tmp_path, monkeypatch):
    from test_generative import tiny

    with LatentComposer(tiny(tmp_path), backend="hf", device="cpu") as m:
        pairs = [("red " + str(i), "blue " + str(i)) for i in range(10)]
        for name in ["a", "b", "c"]:
            m.fit(name, pairs, verify=lambda a, b: (a, b) in pairs)
        op = RelationalOperator(m, "a", "b", "c")
        anchor = [
            [[w + " " + str(i + 2 * j) for j in range(2)] for i in range(2)]
            for w in ("red", "blue", "green")
        ]
        rows = [
            ("red " + str(i), "blue " + str(j), "green " + str((i + j) % 2))
            for i in range(4)
            for j in range(4)
        ]
        check = lambda *r: r in rows
        op.fit(rows, verify=check, rank=2)
        ground = ConceptGrounder(op)
        ok = lambda *r: True
        ground.fit(*anchor, rows, equivalent=ok, verify=check)
        m._sites = (0,)
        y = dict(red="green 5", blue="green 6")
        args = ("red 5", "blue 6", y)
        assert ground.decide(*args)["answer"] == op.compose(*args)["answer"]
        snap = ground.inspect(*args)
        assert len(snap["counterfactuals"]) == 16
        with pytest.raises(ValueError):
            ground.fit(*anchor, rows, equivalent=ok, verify=lambda *r: False)
        assert ground.inspect(*args)["proposal"] == snap["proposal"]
        # Inject controlled observations only for the decision protocol.
        monkeypatch.setattr(
            ground,
            "_inspect",
            lambda *a: dict(original="red", proposal="blue", support=0.99),
        )

        def audit(t):
            return [
                (
                    "red " + str(j),
                    "blue " + str(j),
                    dict(red="green " + str(t), blue="green " + str(t + 1)),
                    "blue",
                )
                for j in range(t, t + 3)
            ]

        a, b, c = map(audit, [10, 20, 30])
        c[0] = (*c[0][:3], "red")
        assert ground.calibrate(a, b, c, verify=ok)["reason"] == "protected veto"
        monkeypatch.setattr(
            ground,
            "_inspect",
            lambda names, v: dict(
                original="red",
                proposal="blue",
                support=-1.0 if v[0][0] == "red 30" else 0.99,
            ),
        )
        assert ground.calibrate(a, b, c, verify=ok)["enabled"]
        assert ground.decide(*args)["action"] == "repair"
        assert ground.decide(*args, protect=True)["action"] == "preserve"
        assert (
            ground.decide(*args[:2], dict(reversed(y.items())))["action"] == "preserve"
        )
        with pytest.raises(ValueError, match="Overlap"):
            ground.calibrate(a, a, c, verify=ok)
        assert ground.decide(*args)["action"] == "preserve"
        monkeypatch.undo()
        op._state["w"] *= 0
        with pytest.raises(ValueError, match="changed"):
            ground.inspect(*args)


def test_agreeing_answers_with_disagreeing_concepts_are_insufficient():
    from origami.evolve.ground72 import _stable

    a = np.array([[1, 3, 0, 1], [0, 1, 0, 1], [2, 0, 0, 1], [0, 2, 0, 1]])
    b = a.copy()
    b[1, 0] = 1
    b[2, -1] = 0
    b[3, 1] = -1
    assert _stable([a, a, b]).tolist() == [True, False, False, False]
