"""Known-answer and real model tests of receiver synthesis."""

import os
from dataclasses import replace
import numpy as np
import pytest
from origami.evolve import Evolve, EvolveConfig
from origami.evolve.synthesis import (
    _select,
    _decide,
    _Panel,
    _compile,
    _paired,
    _truth,
    _design,
    _projection,
)
from origami.evolve.synthesis_capture import capture


def case(i, n=48, xor=False):
    views = 2 if i < 2 else 1
    a, b = np.tile([[1, 1], [-1, 1], [1, -1], [-1, -1]], (n // 4, 1)).T
    y = ((a * b if xor else a) > 0).astype(int)
    # Every surface receiver gets the same scores on every row.
    z = np.zeros((n, views, 2, 2))
    z[:, :, 0, 0] = z[:, :, 1, 1] = 2
    h = np.zeros((n, views, 2, 3, 6))
    h[:, :, 0, 0, 0] = a[:, None]
    h[:, :, 1, 0, 1] = b[:, None]
    h[:, :, :, 1, 2] = np.arange(views)[None, :, None] * 4 + i
    return _Panel(tuple(f"{i}-{j}" for j in range(n)), y, z, h)


def test_distinct_answers_hidden_by_identical_logits():
    panels = [case(i, xor=True) for i in range(4)]
    t, d, v, p = panels
    old, new, r = _select(t, d, [1, 0])
    assert r["recipe"][2] == "quadratic" and r["collisions"]
    assert max(x["accuracy"] for x in r["existing"].values()) == 0.5
    assert (
        max(
            x["accuracy"]
            for x in r["searches"]["probe"]["trials"]
            if x["recipe"][2] == "linear"
        )
        <= 0.75
    )
    assert np.array_equal(new.predict(*v.arrays()), _truth(v, old.inv))
    assert _decide(*panels, old, new, r)["accepted"]
    h = v.h.copy()
    h[:, :, 1] = np.roll(h[:, :, 1], 2, axis=0)
    assert (new.predict(v.arrays()[0], h[:, 0]) == _truth(v, old.inv)).mean() == 0


def test_preservation_and_verification_are_independent_vetoes():
    t, d, v, p = [case(i) for i in range(4)]
    old, new, r = _select(t, d, [1, 0])
    assert _decide(t, d, v, p, old, new, r)["accepted"]
    bad = p.y.copy()
    bad[0] = 0
    q = _decide(t, d, v, replace(p, y=bad), old, new, r)
    assert q["reasons"] == ["protection"] and q["protected"]["broken"] == 2
    assert _decide(t, d, replace(v, y=1 - v.y), p, old, new, r)["reasons"] == [
        "verification"
    ]
    assert (
        "protection"
        in _decide(t, d, v, replace(p, y=np.ones(48, int)), old, new, r)["reasons"]
    )
    with pytest.raises(ValueError, match="disjoint"):
        _decide(t, d, v, v, old, new, r)
    with pytest.raises(ValueError, match="changed"):
        _decide(t, d, v, p, old, new, dict(r, fingerprint="bad"))


def test_projection_removes_format_and_keeps_signal():
    h = case(0).h.copy()
    h[:, 1, :, 0, 4] += 30
    h = h.reshape(-1, 2, 3, 6)
    x, prep = _design(h, "last", True)
    np.testing.assert_allclose(x[::2], x[1::2], atol=1e-8)
    assert np.linalg.norm(x[0] - x[2]) > 1.0
    b = prep[2]
    np.testing.assert_allclose(b @ b.T, np.eye(len(b)), atol=1e-7)
    assert len(_projection(np.zeros((32, 6)))) == 0


def test_compilation_and_locks():
    t, d, v, p = [case(i) for i in range(4)]
    b, c, r = _select(t, d, [1, 0])
    assert c.transform[3].size == 0
    with pytest.raises(ValueError):
        c.transform[4][0] = 0
    with pytest.raises(ValueError):
        _select(t, t, [1, 0])
    with pytest.raises(ValueError):
        _select(t, d, [0, 0])
    with pytest.raises(ValueError):
        replace(t, h=t.h * np.nan)
    with pytest.raises(ValueError):
        replace(t, z=t.z[:, :, 0])
    assert _paired(np.zeros((8, 2)), np.ones((8, 2)), np.ones((8, 2)))["p"] == 1 / 256
    healthy = lambda a: replace(a, z=np.eye(2)[_truth(a, b.inv)].reshape(a.z.shape) * 2)
    panels = [healthy(a) for a in (t, d, v, p)]
    b, c, r = _select(*panels[:2], [1, 0])
    assert "already_sufficient" in _decide(*panels, b, c, r)["reasons"]


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_public_roundtrip(tmp_path, backend):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Metal")
    from test_generative import tiny

    f = tiny(tmp_path, "Qwen3")

    def row(j):
        return dict(
            id=str(j),
            x=[f"red {j}", f"blue {j}"],
            alt=[f"more red {j}", f"more blue {j}"],
            y=j % 2,
        )

    data = [row(i) for i in range(40)]
    config = EvolveConfig(batch=4, depth=2, tokens=6, candidates=0)
    with Evolve(
        f, backend=backend, device="cpu" if backend == "hf" else "auto", config=config
    ) as m:
        key = m.fold.identifier()
        work = m.work.copy()
        _, _, check = capture(m, data[:8], ("x",), [2, 3], set(), set(), check=True)
        assert check["check_max_error"] <= 1e-4
        kwargs = dict(
            train=data[:8],
            development=data[8:16],
            verification=data[16:24],
            protected=data[24:32],
            labels=["red", "blue"],
            inverse=[1, 0],
        )
        selective = m.synthesize_receiver(**kwargs, selective=True)
        assert selective.verify() and selective.report["selective"]
        assert len(selective.predict(data[32:])["rows"]) == 8
        with pytest.raises(ValueError, match="boolean"):
            m.synthesize_receiver(**kwargs, selective="yes")
        r = m.synthesize_receiver(**kwargs)
        assert r.verify() and r.explain()
        assert r.report["decision"]["accepted"] == r.accepted
        if not r.accepted:
            assert r.report["retained_bytes"] == 0 and r._reader.transform is None
        assert len(r.predict(data[32:])["rows"]) == 8
        with pytest.raises(ValueError):
            r.predict([dict(data[0], id="copy")])
        with pytest.raises(ValueError):
            m.synthesize_receiver(**dict(kwargs, verification=data[:8]))
        with pytest.raises(ValueError):
            m.synthesize_receiver(**dict(kwargs, protected=[]))
        assert m.fold.identifier() == key and m.work == work
        r._report["decision"]["accepted"] = not r.accepted
        with pytest.raises(ValueError, match="changed"):
            r.predict(data[32:])
    with pytest.raises(RuntimeError):
        r.verify()


def test_selective_symmetry_and_fallback():
    from origami.evolve.selective_receiver import _fit_one, _selective

    t, d, v, p = [case(i) for i in range(4)]
    base, new, report = _selective(t, d, [1, 0])
    assert _decide(t, d, v, p, base, new, report)["accepted"]
    z, h = v.arrays()
    for kind in ("linear", "quadratic"):
        trial = _fit_one(t, base, ("last", True, kind, 0.3))
        scores = trial.scores(h)
        np.testing.assert_allclose(
            trial.scores(h[:, ::-1]), scores[:, ::-1], rtol=1e-8, atol=1e-8
        )
        np.testing.assert_array_equal(
            replace(trial, threshold=100).predict(z, h), base.predict(z, h)
        )
        assert np.array_equal(trial.predict(z, h), _truth(v, base.inv))
    # A second orientation with identical features cannot supply a signed contrast.
    assert np.array_equal(trial.predict(z, h[:, [0, 0]]), base.predict(z, h))


def test_selective_learning_threshold_never_breaks_a_development_hit():
    from origami.evolve.selective_receiver import _selective, _fit_one

    t, d = case(0), case(1)
    y = d.y.copy()
    y[:5] = 1 - y[:5]
    d = replace(d, y=y)
    base, _, r = _selective(t, d, [1, 0])
    truth = _truth(d, base.inv)
    old = base.predict(*d.arrays()) == truth
    for search in r["searches"].values():
        for item in search["trials"]:
            trial = _fit_one(t, base, item["recipe"], item["threshold"])
            new = trial.predict(*d.arrays()) == truth
            assert not np.any(old & ~new)
