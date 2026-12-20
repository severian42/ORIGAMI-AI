import numpy as np
import pytest
from origami.generative_receiver import inverse_operator
from origami.reconstruction_risk import accept, predict, estimate


def test_dual_inverse_agrees_with_primal():
    rng = np.random.default_rng(30)
    x = rng.normal(size=(5, 8, 13))
    x[:, 3] = x[:, 2]
    mask = np.ones((5, 8))
    mask[:, 7] = 0
    x *= mask[:, :, None]
    gram = x @ x.transpose(0, 2, 1)
    s = rng.normal(size=(5, 8, 1))
    d = x.transpose(0, 2, 1) @ inverse_operator(gram, mask) @ s
    oracle = np.linalg.solve(
        x.transpose(0, 2, 1) @ x + 0.08 * np.eye(13), x.transpose(0, 2, 1) @ s
    )
    np.testing.assert_allclose(d, oracle, atol=1.0e-6)
    assert np.linalg.norm(x @ d - s) < np.linalg.norm(s)
    assert np.linalg.norm(x @ d - s) < np.linalg.norm(x @ x.transpose(0, 2, 1) @ s - s)
    with pytest.raises(ValueError):
        inverse_operator(gram, mask, 0.0)


def test_fix_and_damage():
    pytest.importorskip("sklearn")
    r = np.random.default_rng(77)
    x = r.normal(size=(1200, 3))
    y = (x[:, 0] > 0).astype("i")
    a = estimate(x[:800], np.zeros(800), np.ones(800), y[:800])
    s = predict(a, x[800:])
    assert np.all((s >= 0) & (s <= 1)) and np.all(s.sum(1) <= 1.000001)
    assert np.mean(accept(s) == y[800:]) > 0.95
    assert not accept(s, None).any()
    assert accept(s, 3.0).sum() < accept(s).sum()


def test_paired_gate():
    x = np.random.default_rng(8).uniform(size=(3, 512, 2))
    for k in [None, 1.0, 2.0]:
        np.testing.assert_array_equal(accept(x, k), np.stack([accept(v, k) for v in x]))


def test_known_answer_condition_only():
    from origami.completion_guard import eligible, guard

    assert eligible(" Winter", " The start of")
    assert not eligible(" Start", " The start of")
    assert not eligible(" the", " Early")
    assert not eligible("Winter", " Early")
    prior = np.array([[1, 2, 3]])
    target = np.array([[1, 6, 7]])
    valid = np.array([[True, False, True]])
    after = guard(prior, target, valid)
    assert np.all(after[prior == target] == target[prior == target])
    assert after.tolist() == [[1, 6, 3]]
