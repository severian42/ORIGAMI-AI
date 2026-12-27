"""Small offline controls for adaptive consolidation."""

import json
import numpy as np
import pytest
from origami import AdaptiveConsolidation
from origami.evolve.engram_memory import targets
from origami.evolve.relational_gate import gates, Outputs, promote, Route, MODES


def test_normal_equations():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(12, 7))
    k = x @ x.T
    m, l = rng.normal(size=(2, 12))
    w, b = gates(k, m, l)
    d = np.diag(m - l)
    e = np.eye(len(x))
    contrast = e[::2] - e[1::2]
    metric = e + contrast.T @ contrast
    expected = np.linalg.solve(
        0.72 * e + d @ metric @ d @ k, d @ metric @ (targets(len(x)) - l - w * (m - l))
    )
    assert 0 <= w <= 1 and np.allclose(b, expected)


def test_learns_conditional_expertise_with_identical_aggregate_scores():
    y = targets(16)
    x = np.repeat(np.eye(2), 8, axis=0)
    m = np.where(x[:, 0] > 0, y, -y)
    l = -m
    k = x @ x.T
    w, beta = gates(k, m, l)
    assert w == pytest.approx(0.5)
    # New points have the same context but no query label.
    for feature, choice in ((0, 1), (1, 0)):
        scale = w + np.eye(2)[feature] @ x.T @ beta
        assert abs(scale - choice) < 0.05
    assert np.allclose(gates(k, m, m)[1], 0)


@pytest.mark.parametrize(
    "k", ["local", "global", "shuffled", "average", "memory", "lora"]
)
def test_no_inversion_on_agreement(k):
    a = np.array([0.25, -0.31])
    z = Outputs(a, a * 2, np.ones(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.3)
    score, f = z.choose(k)
    assert np.array_equal(score >= 0, a >= 0) and np.all((f >= 0) & (f <= 1))


def test_selective_application_can_salvage_blocked_update():
    prior = np.array([1.0, -1.0, -1.0, 1.0])
    new = -prior
    out = Outputs(
        new, new, np.array([-1.0, -1.0, 1.0, 1.0]), np.ones(4), np.zeros(4), 0.5
    )
    for k in MODES:
        r, z, e = promote(1, k, [None, 0.0], out, prior, 2)
        assert r.threshold == 0 and np.array_equal(z, targets(4))
        assert not e[0]["accepted"] and e[0]["lost"] == 2
        r, z, _ = promote(1, k, [None], out, prior, 2)
        assert r is None and np.array_equal(z, prior)


def test_preserve_when_no_gain_or_conflicting_evidence():
    a = targets(4)
    out = Outputs(a, a, np.zeros(4), np.ones(4), np.zeros(4), 0.5)
    assert promote(0, "adaptive", [None], out, a, 0)[0] is None
    r = Route(0, "lora", 0.0)
    assert np.array_equal(r.mix(out, -a)[0], -a)


@pytest.mark.parametrize(
    "steps,seed", [(True, 1), (2, 1), (97, 1), (8, -1), (8, False)]
)
def test_bound_before_loading(seed, steps):
    with pytest.raises(ValueError):
        AdaptiveConsolidation("unused", seed=seed, steps=steps)


def test_real_torch_training_restore_and_failure(tmp_path):
    torch = pytest.importorskip("torch")
    from test_generative import tiny

    path = tiny(tmp_path)

    def session():
        return AdaptiveConsolidation(
            path, labels=("red", "blue"), steps=3, device="cpu", backend="hf"
        )

    def verify(p, y):
        return y in p.split()

    def pairs(i, n):
        return [(f"{j} red answer", f"{j} blue answer") for j in range(i, i + n)]

    query = ["46 red answer", "47 blue answer"]
    file = tmp_path / "private.json"
    with session() as s:
        pristine = s.predict(query, trace=True)
        before = s._reader.state()
        for checker in (lambda p, y: None, lambda p, y: True, lambda p, y: False):
            with pytest.raises(ValueError):
                s.teach(
                    pairs(0, 6),
                    calibrate=pairs(6, 3),
                    checks=pairs(9, 4),
                    verify=checker,
                )
        with pytest.raises(ValueError):
            s.teach(
                pairs(0, 6), calibrate=pairs(5, 3), checks=pairs(9, 4), verify=verify
            )
        assert s.version == 0
        first = s.teach(
            pairs(0, 6), calibrate=pairs(6, 3), checks=pairs(9, 4), verify=verify
        )
        assert first["version"] == 1 and len(first["attempts"]) == 6
        assert all(x["norm"] > 0 for x in first["attempts"])
        assert all(torch.equal(v, s._reader.state()[k]) for k, v in before.items())
        once = s.predict(query, trace=True)
        with pytest.raises(ValueError):
            s.teach(
                pairs(0, 6), calibrate=pairs(16, 3), checks=pairs(20, 4), verify=verify
            )
        s.teach(
            pairs(13, 6), calibrate=pairs(19, 3), checks=pairs(22, 4), verify=verify
        )
        final = s.predict(query, trace=True)
        assert s.predict(query, trace=True, version=0) == pristine
        assert s.predict(query, trace=True, version=1) == once
        assert s.predict(query, trace=True, version=2) == final
        for invalid in (-1, True, 3):
            with pytest.raises(ValueError):
                s.predict(query, version=invalid)
        assert s.version == 2
        s.save(file)
        with pytest.raises(FileExistsError):
            s.save(file)
        with pytest.raises(ValueError):
            s.rollback(verify=lambda p, y: False)
        assert s.predict(query, trace=True) == final
        assert s.rollback(verify=verify) == 1 and s.predict(query, trace=True) == once
        assert (
            s.rollback(verify=verify) == 0 and s.predict(query, trace=True) == pristine
        )
    with pytest.raises(RuntimeError):
        s.predict(query)
    with session() as new:
        assert new.restore(file, verify=verify) == 2
        assert new.predict(query, trace=True) == final
        with pytest.raises(ValueError):
            new.restore(file, verify=verify)
    data = json.loads(file.read_bytes())
    data["data"]["events"][0]["decision"] = {"changed": True}
    file.write_text(json.dumps(data))
    with session() as new:
        with pytest.raises(ValueError):
            new.restore(file, verify=verify)
        assert new.version == 0


def test_no_training_and_selective_memory_replay(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from test_generative import tiny
    from origami.evolve.consolidation_backend import Reader

    path = tiny(tmp_path)

    def unexpected(*a, **kw):
        pytest.fail("The memory policy should never enter the LoRA optimizer")

    monkeypatch.setattr(Reader, "fit", unexpected)

    def engine():
        return AdaptiveConsolidation(
            path, device="cpu", backend="hf", strategy="memory", labels=("red", "blue")
        )

    def rows(i):
        return [(f"{j} red more", f"{j} blue more") for j in range(i, i + 3)]

    verify = lambda p, l: l in p.split()
    file = tmp_path / "private.json"
    prompts = list(rows(40)[0])
    with engine() as s:
        for i in (0, 10):
            report = s.teach(
                rows(i), calibrate=rows(i + 3), checks=rows(i + 6), verify=verify
            )
            assert report["attempts"] == [] and report["selected"] is None
            assert report["action"] in ("memory", "preserve")
            if not i:
                old = s.predict(prompts, trace=True)
        assert s.predict(prompts, version=1, trace=True) == old
        final = s.predict(prompts, trace=True)
        s.save(file)
    with engine() as s:
        s.restore(file, verify=verify)
        assert s.predict(prompts, trace=True) == final
        assert s.predict(prompts, trace=True, version=1) == old
    with AdaptiveConsolidation(
        path, device="cpu", backend="hf", labels=("red", "blue")
    ) as other:
        with pytest.raises(ValueError):
            other.restore(file, verify=verify)


def test_invalid_policy():
    with pytest.raises(ValueError):
        AdaptiveConsolidation("unused", strategy="random")
