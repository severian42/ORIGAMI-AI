import numpy as np
import pytest
from origami.relational_memory_v2 import RelationalMemoryV2, BANK


def test_rate_mixture():
    from origami.context_rate import ContextRateMemory

    rng = np.random.default_rng(203)
    single = RelationalMemoryV2(hazard=0.025)
    mixed = ContextRateMemory(rates=(0.025,))
    grid = ContextRateMemory()
    for _ in range(2):
        x = rng.dirichlet(np.ones(4), 4)
        for m in [single, mixed, grid]:
            m.begin(x)
        for i in range(12):
            ids = rng.choice(BANK, 12, replace=False)
            q = single.ask(ids)
            np.testing.assert_allclose(
                single.forecast(ids), mixed.forecast(ids), atol=1e-12
            )
            np.testing.assert_allclose(
                grid.forecast(ids),
                sum(w * f.forecast(ids) for w, f in zip(grid.weights, grid.filters)),
                atol=1e-12,
            )
            np.testing.assert_allclose(grid.values(ids), grid._literal(ids), atol=1e-12)
            for m in [single, mixed, grid]:
                m.observe(q, 1)
            np.testing.assert_allclose(single.change, mixed.change, atol=1e-12)
            assert grid.weights.sum() == pytest.approx(1.0)
