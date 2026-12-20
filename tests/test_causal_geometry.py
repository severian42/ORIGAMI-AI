import numpy as np
import pytest
from origami.causal_geometry import (
    Witnesses,
    probabilities,
    coordinates,
    profile,
    temporal,
    ResponseModel,
)


def test_associative_recovery_and_null():
    rng = np.random.default_rng(22)
    rows = np.array([(i, j, (i + j) % 17) for i in range(17) for j in range(17)])
    rng.shuffle(rows)
    a, b = rows[:-72], rows[-72:]
    w = Witnesses.from_products(a, b[:, :2])
    assert np.array_equal(w.labels, b[:, 2])
    assert np.all(w.labels[w.edges[:, 0]] == w.labels[w.edges[:, 1]])
    z = 7 * np.eye(17)[b[:, 2]]
    direct, null = profile(np.stack([z, np.roll(z, 29, 0)]), w)
    assert np.allclose(direct[0, [0, 6]], 1)
    assert direct[1, 0] < 0.2 and null[0, 6] < 0.2
    rel = coordinates(direct, null, "orig")
    np.testing.assert_allclose(rel[:, :10] + rel[:, 10:], direct, atol=1e-12)
    perm = rng.permutation(17)
    other = Witnesses.from_products(perm[a], perm[b[:, :2]])
    np.testing.assert_allclose(
        profile(np.stack([z, z])[:, :, np.argsort(perm)], other)[0][0],
        direct[0],
        atol=1e-10,
    )
    with pytest.raises(ValueError):
        Witnesses.from_products(a, a[:1, :2])


def test_identical_telemetry_opposite_response():
    # Same multiset of reply rows, hence identical confidence and label histograms.
    truth = np.arange(72) % 12
    w = Witnesses(np.array([(i, i + 12) for i in range(60)]), truth, np.ones(72))
    z = np.eye(12)[truth]
    bad = np.roll(z, 1, 0)
    assert np.allclose(
        probabilities(z).max(1), probabilities(bad).max(1), rtol=1e-14, atol=0
    )
    scores = profile(np.stack([bad, bad, z, bad]), w)[0]
    assert temporal(scores, 0, 1, 2, 3, True)[-10] == 1
    assert temporal(scores, 0, 1, 3, 2, True)[-10] == -1
    assert np.allclose(
        temporal(scores, 0, 1, 3, 2, False), temporal(scores, 0, 1, 2, 3, False)
    )


def test_response_abstains_on_ties():
    class Read:
        def predict(self, x):
            return x[:, 0]

    assert list(ResponseModel(Read(), 0.2).actions([[1], [0.2], [-1]])) == [
        "release",
        "abstain",
        "sustain",
    ]


def test_damage_and_repair_swap_on_action_reversal():
    from origami.causal_geometry import transitions

    y = np.arange(72) % 12
    w = Witnesses(np.array([(0, 12)]), y, np.ones(72))
    z = np.eye(12)[y]
    wrong = np.roll(z, 1, axis=0)
    direct, _ = transitions(wrong, z, wrong, w)
    reverse, _ = transitions(wrong, wrong, z, w)
    assert tuple(direct[:2]) == (1, 0)
    assert tuple(reverse[:2]) == (0, 1)
    np.testing.assert_allclose(direct[4:], -reverse[4:])
