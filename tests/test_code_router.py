import numpy as np
import pytest
from origami.code_router import LocalCodeRouter
from origami.code_memory import transfer_kernel, read_codes
from origami.local_codes import CodeMemory


def test_rekey_and_relabel():
    rng = np.random.default_rng(20)
    z = np.tile(np.arange(3), 12)
    keys = np.eye(3)[z, None, None, :] + rng.normal(0, 0.01, (36, 2, 2, 3))
    a = keys[-9:]
    model = LocalCodeRouter(keys[:-9], (z[:-9] + 1) % 3, a, z[-9:])
    assert np.array_equal(model.source_targets.argmax(-1), z[:-9])
    q = keys[:6, -1]
    base = model.scores(q)
    shift = rng.normal(size=(1, 2, 3))
    model.align(a[:, -1] + shift)
    np.testing.assert_allclose(model.scores(q + shift), base)
    assert np.array_equal(model.predict(q + shift), z[:6])
    with pytest.raises(ValueError):
        model.align(a[:-1, -1])
    with pytest.raises(ValueError):
        LocalCodeRouter(keys[:-9], z[:-9], a, z[-9:] * 0)


def test_readout_equivalent():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 2, 24))
    y = rng.dirichlet(np.ones(3), size=30)
    model = CodeMemory(x[:30], y)
    expected = read_codes(*transfer_kernel(x[:30], x[30:]), y, 0.3) * 8
    np.testing.assert_allclose(model.scores(x[30:]), expected, atol=1.0e-9)
