import numpy as np
import pytest
from origami.relational_memory import RelationalMemory
from origami.context_memory import ContextMemory, HYP, _parts, _scores
from origami.relational_queries import value, RelationalQuestions


def test_history_and_new_gated():
    rng = np.random.default_rng(368)
    x = np.eye(4)[rng.integers(0, 4, size=(320, 6))]
    assert HYP.shape == (174960, 3)
    a, b = _parts(x)
    rule = HYP[12225]
    y = _scores(a, b, rule[None])[0]
    m = ContextMemory().fit(x[:176], y[:176])
    assert m.conditional
    m.adapt(x[176:240], y[176:240])
    np.testing.assert_array_equal(m.predict(x[240:]), y[240:])
    assert abs(m.post.sum() + m.gated.sum() - 1) < 1e-9


def test_information_value():
    rng = np.random.default_rng(2026)
    p = rng.dirichlet(np.ones(54)).reshape(-1, 2)
    v = rng.uniform(-0.8, 0.8, (64, 27))
    np.testing.assert_allclose(
        value(v, p, "geometry"), value(v, p, "direct"), atol=1.0e-13
    )
    x = np.eye(4)[rng.integers(0, 4, size=(64, 6))]
    y = rng.choice([-1, 1], size=64)
    m = RelationalMemory(beam=1).fit(x, y)
    q = RelationalQuestions(m, x)
    j = q.ask()
    q.update(j, y[j])
    with pytest.raises(ValueError):
        q.update(j, y[j])
    assert q.ask() != j
