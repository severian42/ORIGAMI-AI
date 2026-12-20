import numpy as np
import pytest
import inspect
from origami.inquiry.adaptive_policy import decision, predict, measurements
from origami.inquiry.adaptive_reader import AdaptiveMemory


def sample():
    rng = np.random.default_rng(932)
    E = rng.normal(size=(6, 8, 24))
    E /= np.linalg.norm(E, axis=2, keepdims=True)
    return dict(
        E=E,
        H=E[:, 0],
        r=np.eye(3)[[0, 1, 0, 0, 1, 1]],
        A=rng.random((6, 3, 8)),
        B=rng.random((6, 3, 8)),
        l=rng.random((6, 3)),
        m=rng.random((6, 3)),
        length=rng.integers(1, 15, size=(6, 9)),
        standard=rng.normal(size=(6, 9)),
        medoid=np.column_stack([rng.random((6, 8)), np.full(6, -1e4)]),
    )


def test_actions_and_protection():
    z = np.eye(4)
    assert decision(z).tolist() == [0, 1, 2, 3]
    assert decision(z, restricted=True).tolist() == [0, 1, 0, 0]
    assert decision(np.array([[0, 0.1, 0, 0]]), 0.12).item() == 0
    assert decision(np.zeros((1, 4))).item() == 0
    with pytest.raises(ValueError):
        decision(np.full((1, 4), np.nan))
    assert "options" not in inspect.signature(AdaptiveMemory.ask).parameters


def test_row_isolation_permutation_and_contrast():
    z = sample()
    p = [1, 3, 5, 7, 0, 2, 4, 6]
    alt = dict(z, E=z["E"][:, p], A=z["A"][:, :, p], B=z["B"][:, :, p])
    for k in ["medoid", "standard", "length"]:
        alt[k] = z[k][:, p + [8]]
    for name in ["positive", "base", "signed"]:
        x = measurements(z, name)
        np.testing.assert_allclose(measurements(alt, name), x, atol=1e-6)
        np.testing.assert_allclose(
            measurements({k: v[:1] for k, v in z.items()}, name), x[:1], atol=1e-6
        )
    a, b = measurements(z, "signed"), measurements(z, "positive")
    assert a.shape == b.shape and not np.allclose(a, b)
    np.testing.assert_allclose(
        a[:, : measurements(z, "base").shape[1]], measurements(z, "base")
    )


def test_equal_affinity_opposite_question():
    z = sample()
    for name in ["A", "B"]:
        z[name][:] = 0
        z[name][:, 0, :4] = 1
        z[name][:, 1, 4:] = 1
    z["r"][:] = [1, 0, 0]
    a = measurements(z, "signed")
    z["r"][:] = [0, 1, 0]
    b = measurements(z, "signed")
    # The proposal does not move but projection on requested minus opposing support reverses.
    j = measurements(z, "base").shape[1]
    assert (a[:, j] > 0).all()
    np.testing.assert_allclose(a[:, j], -b[:, j])


def test_tree_and_signed_gain():
    par = dict(
        mean=np.zeros(1),
        sd=np.ones(1),
        roots=np.array([0]),
        depth=np.array(1),
        feature=np.array([0, -1, -1]),
        threshold=np.zeros(3),
        left=np.array([1, -1, -1]),
        right=np.array([2, -1, -1]),
        values=np.eye(4)[[0, 1, 3]],
    )
    assert decision(predict(par, np.array([[0], [1]]))).tolist() == [1, 3]
