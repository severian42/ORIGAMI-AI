import numpy as np
from origami.reliability_v2 import (
    coherent,
    fit_path,
    ReliabilityV2,
    persistence,
    observations,
)
from origami.code_memory import transfer_kernel, read_codes


def test_coherence_projection():
    np.testing.assert_allclose(coherent([0.8, 0.7, 0.9]), [0.8, 0.8, 0.8])
    rng = np.random.default_rng(38)
    p = coherent(rng.normal(0.5, 0.5, (80, 3)))
    a, b, c = p.T
    assert np.all(c >= a + b - 1 - 1e-10) and np.all(c <= np.minimum(a, b) + 1e-10)
    np.testing.assert_allclose(p, coherent(p), atol=1e-11)


def test_trigger_and_roundtrip():
    q = persistence([[0.5, 0.5], [0.4, 0.4], [0.3, 0.6]], 0)
    np.testing.assert_allclose(q, [[0.1, 0.1, 1, 1, 1], [0.2, -0.1, 1, 0, 0]])
    rng = np.random.default_rng(41)
    z = rng.normal(size=(9, 2, 18, 2, 3))
    t = rng.dirichlet(np.ones(3), (9, 72))
    f = observations(z, np.arange(18) % 3, t, np.ones(6), 5)
    v = observations(
        z + rng.normal(size=z.shape[:-1] + (1,)), np.arange(18) % 3, t, np.ones(6), 5
    )
    for a, b in zip(f, v):
        np.testing.assert_allclose(a, b, atol=1e-10)
    m = next(fit_path(f, np.tile(q, (4, 1)), "paired", 2, 0.2, [1.0]))
    np.testing.assert_allclose(ReliabilityV2.loads(m.dumps()).predict(f), m.predict(f))


def test_query_isolation():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(9, 2, 10))
    q = rng.normal(size=(6, 2, 10))
    y = np.eye(3)[np.arange(9) % 3]
    p = read_codes(*transfer_kernel(x, q), y, 0.1)
    q[1:] += 1000.0
    np.testing.assert_allclose(p[0], read_codes(*transfer_kernel(x, q), y, 0.1)[0])
