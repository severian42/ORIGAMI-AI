import numpy as np
import pytest
from origami.counterfactual import decompose, select, score_features, Verifier


def test_cross_recovers_only_mixed_term():
    rng = np.random.default_rng(31)
    z = rng.normal(size=(9, 6, 2, 2, 4))
    left = rng.normal(size=(9, 6, 2, 1, 4))
    right = rng.normal(size=(9, 6, 1, 2, 4))

    def term(x):
        v = x.reshape(9, 6, 4, 4)
        return decompose(v - v[:, :1])[:, :, 3, :]

    q = rng.normal(size=(9, 1, 2, 2, 4))
    np.testing.assert_allclose(term(z), term(z + left + right + q), atol=1.0e-13)
    signal = np.zeros_like(z)
    signal[:, 2, 0, 0, 1] = 4.0
    np.testing.assert_allclose(term(signal + left + right + q)[:, 2, 1], 4.0)
    assert np.max(np.abs(term(left + right + q))) < 1.0e-12


def test_exact_budget_and_default():
    z = np.array([[2.0, 2.0, 1.0], [1.0, 5.0, 2.0], [8.0, 4.0, 8.0], [0.0, -1.0, 2.0]])
    assert select(z)[0].tolist() == [0, 1, 0, 2]
    assert select(z, budget=1)[0].tolist() == [0, 1, 0, 0]
    assert select(z, margin=3.0)[0].tolist() == [0, 1, 0, 0]
    with pytest.raises(ValueError):
        select(z, budget=5)


def test_blind_features_and_reversible_basis():
    r = np.random.default_rng(909)
    data = dict(
        scores=r.normal(size=(8, 10, 3)),
        basic=r.normal(size=(8, 10, 16)),
        lex=r.normal(size=(8, 10, 2, 4)),
        length=np.ones(8),
        lfm=r.normal(size=(8, 10, 1, 4)),
        smol=r.normal(size=(8, 10, 4, 4)),
    )
    orig = score_features(data, "orig")
    raw = score_features(data, "raw")
    assert orig.shape == raw.shape
    np.testing.assert_array_equal(orig[:, :, :-20], raw[:, :, :-20])
    a, b, c, d = decompose(data["smol"]).transpose(2, 0, 1, 3)
    np.testing.assert_allclose(
        np.stack([a, a - b, a - c, d + a - b - c], 2), data["smol"], atol=1.0e-13
    )
    for mode in ["prior", "tail"]:
        np.testing.assert_equal(
            score_features(data, mode),
            score_features(
                {k: v for k, v in data.items() if k not in ["lfm", "smol", "length"]},
                mode,
            ),
        )
    data["length"] *= 0
    np.testing.assert_array_equal(
        score_features(data, "raw"), score_features(data, "orig")
    )


def test_learned_ranker():
    pytest.importorskip("scipy")
    r = np.random.default_rng(782)
    v = r.normal(size=(420, 6, 3))
    y = np.eye(6, dtype=bool)[(v[:, :, 0] - v[:, :, 2]).argmax(1)]
    model = Verifier("softmax", 0.3).fit(v[:300], y[:300])
    assert np.mean(model.score(v[300:]).argmax(1) == y[300:].argmax(1)) > 0.95
