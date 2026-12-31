"""Tests of paired score measurement and the differentiable Evolve objective."""

import numpy as np
import pytest
from origami.evolve import contrast_profile, contrast_loss

LABELS = [[0, 1]]
EXAMPLE = np.array([[[[3, 0, 1], [4, 1, 0]], [[0, 3, 1], [1, 4, 0]]]], dtype=np.float32)


def test_shared_offsets_can_override_a_good_distinction():
    ideal = contrast_profile(EXAMPLE, LABELS)[0]
    assert ideal.margins == (3, 3) and ideal.diagnosis == "preserve"
    # Another action wins the entire first presentation, and a different one the second.
    bias = np.array([[0, 0, 10], [10, 0, 0]])
    shifted = contrast_profile(EXAMPLE + bias, LABELS)[0]
    assert shifted.margins == ideal.margins
    assert shifted.diagnosis == "check_readout" and shifted.correct == 1
    assert not shifted.complete


def test_invariance_order_and_reversal():
    x = EXAMPLE.copy()
    x[:, :, 1, :] = x[:, ::-1, 1, :].copy()
    row = contrast_profile(x, LABELS)[0]
    assert row.margins == (3, -3) and row.diagnosis == "check_view"
    z = np.concatenate([EXAMPLE, EXAMPLE[:, ::-1], x])
    a, b, c = contrast_profile(z, LABELS * 3)
    assert a.complete and b.diagnosis == "check_distinction"
    assert c == row
    assert contrast_profile(EXAMPLE[:, ::-1], [[1, 0]])[0] == a
    assert contrast_profile(EXAMPLE[:, :, :, [2, 0, 1]], [[1, 2]])[0] == a


def test_ties_are_not_mastery():
    x = np.zeros_like(EXAMPLE)
    r = contrast_profile(x, LABELS)[0]
    assert r.correct == 0 and r.ties == 4 and not r.complete and not r.separated


@pytest.mark.parametrize(
    "answers",
    [
        [[1, 1]],
        [[0, 3]],
        [[0, -1]],
        [[0.0, 1.0]],
        [[False, True]],
        [1, 2],
        [],
        [[0, 1], [0, 1]],
    ],
)
def test_bad_reference_rejected(answers):
    with pytest.raises(ValueError):
        contrast_profile(EXAMPLE, answers)


def test_nonfinite_or_incomplete_panel():
    with pytest.raises(ValueError):
        contrast_profile(EXAMPLE * np.nan, LABELS)
    with pytest.raises(ValueError):
        contrast_profile(EXAMPLE[0], LABELS)
    with pytest.raises(ValueError):
        contrast_loss(EXAMPLE, LABELS, backend="madeup")


def test_explicit_pair_differences():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(16, 2, 2, 7))
    y = [rng.choice(7, size=2, replace=False) for _ in range(len(x))]
    for a, (b, c), r in zip(x, y, contrast_profile(x, y)):
        expected = [
            (a[0, j, b] - a[0, j, c] - a[1, j, b] + a[1, j, c]) / 2 for j in (0, 1)
        ]
        np.testing.assert_allclose(r.margins, expected)
        assert r.correct == int(
            (a[0].argmax(1) == b).sum() + (a[1].argmax(1) == c).sum()
        )


def test_torch_signal_and_gradient():
    torch = pytest.importorskip("torch")
    raw = EXAMPLE.copy()
    raw[:, :, 1] = EXAMPLE[:, ::-1, 1]
    x = torch.tensor(raw, requires_grad=True)
    loss = contrast_loss(x, LABELS, backend="hf")
    expected = np.log(1 + (np.exp(-3) + np.exp(3)) / 2)
    assert float(loss.detach()) == pytest.approx(expected)
    assert float(
        contrast_loss(
            x + torch.tensor([8.0, 4.0, 9.0]), LABELS, backend="torch"
        ).detach()
    ) == pytest.approx(expected)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, 0, 1, 0] < x.grad[0, 0, 0, 0] < 0
    assert torch.equal(x.grad[:, 0], -x.grad[:, 1])
    assert float(contrast_loss(x.detach() - x.grad, LABELS, backend="torch")) < expected


def test_mlx_signal_and_gradient():
    mx = pytest.importorskip("mlx.core")
    raw = EXAMPLE.copy()
    raw[:, :, 1] = EXAMPLE[:, ::-1, 1]
    value, g = mx.value_and_grad(lambda z: contrast_loss(z, LABELS, backend="mlx"))(
        mx.array(raw)
    )
    expected = np.log(1 + (np.exp(-3) + np.exp(3)) / 2)
    assert value.item() == pytest.approx(expected)
    assert g[0, 0, 1, 0].item() < g[0, 0, 0, 0].item() < 0
    np.testing.assert_allclose(np.asarray(g[:, 0]), -np.asarray(g[:, 1]))


def test_strategy_shift_splits_relative_changes():
    from origami.evolve.harness_scores import strategy_shift

    z = np.zeros((2, 2))
    mean, share = strategy_shift(z, [[5, 1], [7, 7]])
    assert mean == (1, -1) and share == pytest.approx(0.5)
    assert strategy_shift(z, [[2, 1], [1, 2]]) == ((0, 0), 0)
    assert strategy_shift(z, [[2, 1], [4, 3]]) == ((0.5, -0.5), 1)
    assert strategy_shift(z, [[2, 2], [7, 7]]) == ((0, 0), None)
    for bad in [z[:1], z[:, :1], z + np.inf, z[None, :], [0], z[0]]:
        with pytest.raises(ValueError):
            strategy_shift(bad, bad)
    with pytest.raises(ValueError):
        strategy_shift(z, np.ones((3, 2)))
    with pytest.raises(ValueError):
        strategy_shift(z - 1e308, z + 1e308)


def test_anchor_checks():
    from origami.evolve import contrast_anchor

    with pytest.raises(ValueError):
        contrast_anchor(EXAMPLE[0], EXAMPLE[0], backend="hf")
    with pytest.raises(ValueError):
        contrast_anchor(EXAMPLE, EXAMPLE[0], backend="mlx")
    with pytest.raises(ValueError):
        contrast_anchor(EXAMPLE, EXAMPLE, backend="unknown")
    with pytest.raises(ValueError):
        contrast_anchor(EXAMPLE, EXAMPLE, backend="hf", mode="other")


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_anchor_preserves_difference_and_detaches_parent(backend):
    from origami.evolve import contrast_anchor

    parent = np.zeros_like(EXAMPLE)
    delta = np.array([[[[1, -1, 0]], [[-1, 1, 0]]]], dtype=np.float32)
    common = np.array([1, -1, 0], dtype=np.float32)

    def measure(x, p, mode="common"):
        return contrast_anchor(x, p, backend=backend, mode=mode)

    if backend == "torch":
        torch = pytest.importorskip("torch")
        make = torch.tensor
        p = make(parent, requires_grad=True)
        x = make(parent + delta + common, requires_grad=True)
        value = measure(x, p)
        value.backward()
        assert p.grad is None
        grad = x.grad.numpy()
    else:
        mx = pytest.importorskip("mlx.core")
        make = mx.array
        p = make(parent)
        x = make(parent + delta + common)
        value, (g, zero) = mx.value_and_grad(measure, argnums=(0, 1))(x, p)
        assert not np.any(np.asarray(zero))
        grad = np.asarray(g)

    assert value.item() == pytest.approx(2 / 3)
    assert measure(x, p, "individual").item() == pytest.approx(4 / 3)
    assert measure(make(parent + delta + 3), p).item() == pytest.approx(0)
    np.testing.assert_allclose(grad[:, 0], grad[:, 1])
    assert measure(x - make(grad), p).item() < value.item()
