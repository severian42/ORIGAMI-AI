"""A coordinate-free endpoint, distinct orders, damaged observations and alias checks."""

from itertools import product
import os
import numpy as np
import pytest
from origami.evolve import discover_dynamics, resolve_commands, Evolve, EvolveConfig
from origami.evolve.dynamics import _values, _program, _unique, _words, _run
from origami.evolve.dynamics_language import _gate, _effect_space, _targets

S = ("x", "y", "z")


def endpoint(seq):
    h = 1j
    p = 0j
    for s in seq:
        if s == "x":
            p += h
        else:
            h *= 1j if s == "z" else -1j
    return int(p.real > 0)


def audits():
    def rows(n):
        return [
            dict(steps=w, y=endpoint(w))
            for w in [s + ("x",) * (n - 3) for s in product(S, repeat=3)]
        ]

    return dict(verification=rows(11), protected=rows(9))


@pytest.fixture(scope="module")
def receiver():
    r = discover_dynamics(S, query=endpoint, **audits())
    assert r.verify() and r.accepted
    return r


def test_identify_and_replay(receiver):
    rec = receiver.report
    assert 1 <= rec["checks"] <= 32
    assert rec["search_space"] == 746496 and rec["survivors"] > 1
    assert len(receiver.distinctions()) == 2
    rec["accepted"] = False
    assert receiver.accepted
    assert receiver.predict(("y", "x"))["answer"] == 1
    assert receiver.predict(("x", "y"))["answer"] == 0
    assert len(receiver.predict(("y", "x"), trace=True)["states"]) == 3
    rng = np.random.default_rng(394)
    for n in [0, 1, 5, 26, 60, 120, 256]:
        seq = [S[i] for i in rng.integers(3, size=n)]
        assert receiver.predict(seq)["answer"] == endpoint(seq)
    for word in ("xx", ["z"] * 257, ["missing"]):
        with pytest.raises(ValueError):
            receiver.predict(word)
    assert _effect_space(receiver).shape[0] == 3


def test_orientation_and_equivalence_identity():
    rng = np.random.default_rng(9)
    pool = rng.integers(72, size=(10, 4), dtype=np.uint8)
    pool[:, 0] %= 2
    w = _words(3, 5)
    assert _unique(pool[[0, 0]], w)
    assert not _unique(pool, w)
    many = np.repeat(pool[:1], 460, axis=0)
    assert _unique(many, w)
    assert not _unique(np.vstack([many, pool]), w)
    for word in [(), (0, 2, 1), (1, 2) * 15, (1, 2, 2, 0) * 42]:
        values = _values(pool, word)
        for row, v in zip(pool, values):
            assert int(v) == _run(_program((0, 1, 2), row), word)["coordinate"]


def test_rejection():
    r = discover_dynamics(S, query=endpoint, budget=1, **audits())
    assert r.report["checks"] == 1 and r.predict(["x"])["answer"] is None
    assert not r.accepted and "ambiguous" in r.explain()
    with pytest.raises(ValueError):
        r.distinctions()
    with pytest.raises(ValueError):
        resolve_commands(r, ["x"], probe=lambda *a: 0, budget=3)
    r = discover_dynamics(S, observations=[dict(steps=(), y=1)], **audits())
    assert r.report["reasons"] == ["inconsistent"]
    for key in ("protected", "verification"):
        panels = audits()
        panels[key][0]["y"] ^= 1
        r = discover_dynamics(S, query=endpoint, **panels)
        assert not r.accepted and r.report["reasons"] == [key]
        assert r.report["program"] is None
    r._report["accepted"] = True
    with pytest.raises(ValueError):
        r.predict(["x"])


def test_bad_input():
    for opts in (dict(budget=0), dict(seed=True), dict(budget=129)):
        with pytest.raises(ValueError):
            discover_dynamics(S, query=endpoint, **audits(), **opts)
    with pytest.raises(ValueError):
        discover_dynamics(["x", "x"], query=endpoint, **audits())
    with pytest.raises(ValueError):
        discover_dynamics(S, query=lambda s: 2, **audits())
    panels = audits()
    with pytest.raises(ValueError):
        discover_dynamics(S, observations=panels["protected"], **panels)
    panels["verification"][0]["steps"] = []
    with pytest.raises(ValueError):
        discover_dynamics(S, query=endpoint, **panels)


def test_probe_and_budget(receiver):
    vocab = {"advance": "x", "right": "y", "left": "z"}
    calls = []

    def oracle(a, t, b):
        calls.append((a, t, b))
        return endpoint(a + (vocab[t],) + b)

    phrases = ["right", "advance", "right", "left"]
    r = resolve_commands(receiver, phrases, probe=oracle, budget=96)
    assert r.verify()
    assert len(calls) == len(set(calls)) == r.report["checks"]
    assert r.predict(phrases)["commands"] == ["y", "x", "y", "z"]
    assert r.predict(["unknown"])["answer"] is None
    assert r.predict(["x", "z"])["answer"] == 0
    assert r.predict(phrases)["answer"] == endpoint(("y", "x", "y", "z"))
    t = resolve_commands(receiver, phrases, probe=oracle, budget=1)
    assert t.report["checks"] == 1 and t.predict(phrases)["answer"] is None
    wrong = [True]

    def corrupted(*args):
        return oracle(*args) ^ int(wrong.pop() if wrong else 0)

    result = resolve_commands(receiver, ["right"], probe=corrupted, budget=32)
    assert result.predict(["right"])["answer"] is None
    y, n = _targets(receiver, phrases, oracle)
    assert n == 8 and list(y) == [1, 0, 1, 2]
    r._report["checks"] = 0
    with pytest.raises(ValueError):
        r.predict(phrases)


def test_guard():
    y = np.arange(10) % 3
    z = y.copy()
    z[0] = -1
    assert _gate((z, y), (y, y))["accepted"]
    assert not _gate((y, y), (z, y))["accepted"]
    assert not _gate((y - 1, y), (y, y))["accepted"]


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_native_commands(backend, tmp_path, receiver):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Needs Metal")
    from test_generative import tiny

    path = tiny(tmp_path, "Qwen3")
    colors = ("red", "blue", "green")

    def rows(i):
        return [f"{s} {j}" for j in (i, i + 1) for s in colors]

    def check(a, p, b):
        return endpoint(a + (S[colors.index(p.split()[0])],) + b)

    cfg = EvolveConfig(tokens=6, depth=2, batch=6, candidates=0)
    with Evolve(
        path, backend=backend, device="cpu" if backend == "hf" else "auto", config=cfg
    ) as e:
        old = e.fold.identifier()
        args = dict(
            train=rows(1),
            development=rows(4),
            verification=rows(7),
            protected=rows(9),
            probe=check,
        )
        m = e.bind_dynamics(receiver, **args)
        assert m.verify() and e.fold.identifier() == old
        assert m.predict(["y", "x"])["answer"] == 1
        x = m.translate(["blue 14", "blue 14"])
        assert x["work"]["prompts"] == int(m.accepted)
        assert m.report["work"]["train"]["checks"] == 12
        with pytest.raises(ValueError):
            e.bind_dynamics(receiver, **dict(args, protected=rows(4)))
    with pytest.raises(RuntimeError):
        m.verify()
