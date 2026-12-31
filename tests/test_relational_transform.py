"""Crossed effects, no-write guarantees and backend parity."""

import numpy as np
import pytest

from origami.evolve import RelationalTransform


def inputs():
    # Two independent pairwise agreements. The label changes with either one.
    fields = np.eye(8)[[[0, a, 2, b] for a in (0, 1) for b in (2, 3)]]
    states = np.tile([0.0, 2.0, -1.0], (4, 1))
    gradients = np.tile([1.0, 0.0, 0.0], (4, 1))
    return dict(
        fields=fields,
        states=states,
        answers=np.array([0, 1, 1, 0]),
        protected=-states,
        gradients=gradients,
    )


def test_conjunction_generalizes_to_new_coordinates_and_reverses():
    args = inputs()
    adapter = RelationalTransform.fit(**args)
    novel = np.roll(args["fields"], 4, axis=2)
    h = args["states"].copy()
    new = adapter.apply(novel, h, dose=0.12)
    assert np.array_equal(new[:, 0] < 0, args["answers"])
    assert np.all(
        np.linalg.norm(new - h, axis=1) <= 0.120001 * np.linalg.norm(h, axis=1)
    )
    assert np.array_equal(new[:, 1:], h[:, 1:])
    assert np.array_equal(h, args["states"])
    assert np.array_equal(adapter.apply(novel, h, dose=0), h)
    assert np.array_equal(adapter.apply(novel, -h, dose=0.12), -h)
    assert np.array_equal(adapter.apply(novel, 0 * h, dose=0.12), 0 * h)
    assert np.array_equal(adapter.apply(novel[:1], h[:1], dose=0.12), new[:1])


def test_linear_control_cannot_represent_centered_xor():
    u, v = np.eye(2)
    x = np.array([[u, a * u, v, b * v] for a in (-1, 1) for b in (-1, 1)])
    # Sign twins give zero activation mean, so the only varying cosines are a and b.
    args = {k: np.concatenate((t, t)) for k, t in inputs().items()}
    args["fields"] = np.concatenate((x, -x))
    with pytest.raises(ValueError, match="cannot separate"):
        RelationalTransform.fit(**args, order=1)
    op = RelationalTransform.fit(**args)
    r, _ = op.scores(args["fields"], args["states"])
    assert np.array_equal(r < 0, args["answers"])


def test_conventions_and_orthogonal_change_of_basis():
    a = inputs()
    x, h = a["fields"], a["states"]
    op = RelationalTransform.fit(**a)
    u = np.linalg.qr(np.random.default_rng(5).normal(size=(8, 8)))[0]
    rotated = RelationalTransform.fit(**{**a, "fields": x @ u})
    np.testing.assert_allclose(op.scores(x, h), rotated.scores(x @ u, h), atol=1e-10)
    flipped = RelationalTransform.fit(**{**a, "answers": 1 - a["answers"]})
    np.testing.assert_allclose(op.scores(x, h)[0], -flipped.scores(x, h)[0])
    # No writes when the margin is below the declared threshold.
    assert np.array_equal(op.apply(x, h, dose=0.2, minimum=1), h)


@pytest.mark.parametrize(
    "key, value",
    [
        ("order", True),
        ("order", 0),
        ("order", 3),
        ("ridge", 0),
        ("ridge", np.nan),
        ("answers", [1, 1, 1, 1]),
        ("answers", [1.0, 0.0, 0.0, 1.0]),
        ("answers", [0, 1]),
        ("answers", [0, 1, 1, 2]),
        ("gradients", np.zeros((4, 3))),
        ("fields", np.ones((4, 4, 4))),
        ("fields", np.ones((4, 1, 4))),
        ("gradients", np.full((4, 3), np.inf)),
        ("protected", np.ones((4, 2))),
        ("states", np.zeros((3, 3))),
    ],
)
def test_fit_rejects_invalid_evidence(key, value):
    with pytest.raises(ValueError):
        RelationalTransform.fit(**{**inputs(), key: value})


def test_inference_rejects_bad_input():
    a = inputs()
    model = RelationalTransform.fit(**a)
    for kw in [
        dict(dose=0.251),
        dict(dose=-1),
        dict(dose=True),
        dict(dose=0.1, minimum=np.nan),
        dict(dose=0.1, threshold=-2),
    ]:
        with pytest.raises(ValueError):
            model.apply(a["fields"], a["states"], **kw)
    with pytest.raises(ValueError):
        model.scores(a["fields"][:, :-1], a["states"])
    with pytest.raises(ValueError):
        model.scores(a["fields"], a["states"] * np.nan)


def test_apple_native_matches_reference():
    mx = pytest.importorskip("mlx.core")
    a = inputs()
    op = RelationalTransform.fit(**a)
    x, h = a["fields"].astype("f"), a["states"].astype("f")
    for sign in (-1, 1):
        np.testing.assert_allclose(
            np.asarray(op.apply_mlx(mx.array(x), mx.array(sign * h), dose=0.15)),
            op.apply(x, sign * h, dose=0.15),
            atol=1e-6,
        )
    with pytest.raises(ValueError):
        op.apply_mlx(mx.array(x), mx.full(h.shape, mx.inf), dose=0.1)


def test_bound_cannot_be_bypassed_when_reconstructing_from_arrays():
    from dataclasses import replace

    op = RelationalTransform.fit(**inputs())
    with pytest.raises(ValueError):
        replace(op, direction=100 * op.direction)
    with pytest.raises(ValueError):
        replace(op, interaction=op.interaction[:1])
    with pytest.raises(ValueError):
        replace(op, width=3)


def test_fixed_dose_respects_scope_and_abstention():
    a = inputs()
    h, x = a["states"], a["fields"]
    op = RelationalTransform.fit(**a)
    new = op.apply(x, h, dose=0.07, fixed=True)
    np.testing.assert_allclose(
        np.linalg.norm(new - h, axis=-1), 0.07 * np.linalg.norm(h, axis=-1)
    )
    assert np.array_equal(-h, op.apply(x, -h, dose=0.07, fixed=True))
    assert np.array_equal(h, op.apply(x, h, dose=0.07, fixed=True, minimum=1))
    with pytest.raises(ValueError):
        op.apply(x, h, dose=0.07, fixed="yes")


def test_native_fixed_dose():
    mx = pytest.importorskip("mlx.core")
    a = inputs()
    op = RelationalTransform.fit(**a)
    x, h = a["fields"].astype("f"), a["states"].astype("f")
    out = op.apply_mlx(mx.array(x), mx.array(h), dose=0.12, fixed=True)
    np.testing.assert_allclose(
        np.asarray(out), op.apply(x, h, dose=0.12, fixed=True), atol=1e-6
    )
