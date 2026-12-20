import numpy as np
import pytest

from origami.representation_training import interaction, loss_and_write


class Backend:
    float32 = np.float32
    array = staticmethod(
        lambda x: np.asarray(x, dtype=np.int32 if isinstance(x[0], int) else np.float32)
    )
    rsqrt = staticmethod(lambda x: 1 / np.sqrt(x))
    sum = staticmethod(np.sum)
    mean = staticmethod(np.mean)


def test_shared_change():
    x = np.random.default_rng(58).normal(size=(16, 12)).astype("f")
    _, z = loss_and_write(Backend, x, "orig", 0.5)
    mixed = interaction(Backend, z)
    np.testing.assert_allclose(mixed[:, 0], mixed[:, 1], atol=2e-6)
    for pattern in [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1]]:
        delta = (z - x).reshape(4, 4, -1)
        np.testing.assert_allclose(
            (delta * np.array(pattern)[None, :, None]).sum(1), 0, atol=2e-6
        )
    _, swapped = loss_and_write(Backend, x, "orig", 1.0)
    _, back = loss_and_write(Backend, swapped, "orig", 1.0)
    np.testing.assert_allclose(x, back, atol=1e-6)
    _, wrong = loss_and_write(Backend, x, "sham", 0.5)
    assert not np.allclose(wrong, z)
    _, plain = loss_and_write(Backend, x, "minus_u")
    np.testing.assert_array_equal(plain, x)


def test_quality_and_stability():
    q = np.array([1.0, -1.0, -1.0, 1.0], dtype="f")[:, None]
    a = np.vstack([q, q])
    loss, b = loss_and_write(Backend, a, "orig")
    assert abs(loss) < 1.0e-5
    np.testing.assert_array_equal(a, b)
    bad, _ = loss_and_write(Backend, np.vstack([q, -q]), "orig")
    assert bad > 0.99
    with pytest.raises(ValueError):
        loss_and_write(Backend, q, "orig")


def test_paired_training_public_api():
    from origami.paired_training import PairedObjective, validate_worlds

    tokens = np.arange(32).reshape(16, 2)
    labels = np.array([0, 1, 1, 0, 0, 1, 1, 0, 10, 20, 20, 10, 10, 20, 20, 10])
    assert validate_worlds(tokens, labels).tolist() == [
        list(range(8)),
        list(range(8, 16)),
    ]
    assert PairedObjective().weight == 0
    assert PairedObjective("orig").weight == 0.35
    for v in (
        np.roll(labels, 2),
        labels[:8],
        np.zeros_like(labels),
        labels.astype(float),
    ):
        with pytest.raises(ValueError):
            validate_worlds(tokens, v)
    for kw in (dict(method="bad"), dict(strength=1.1), dict(weight=np.nan)):
        with pytest.raises(ValueError):
            PairedObjective(**kw)
