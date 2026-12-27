"""Dynamic Engram regressions. All assets are generated in memory or locally."""

import json
import numpy as np
import pytest
from origami import DynamicEngram
from origami.evolve.engram_memory import (
    Memory,
    Table,
    View,
    authorize,
    cues,
    intervene,
    join,
    solve,
    targets,
)


def fixture(n=24):
    rng = np.random.default_rng(623)
    codes = targets(n)
    x = rng.normal(0, 0.1, (n, 12))
    x[:, 0] = codes
    h = rng.normal(0, 0.2, (n, 12))
    h[:, 1] = codes
    tokens = tuple((i, int(3 + y), 1, 1) for i, y in enumerate(codes))
    rows = tuple(
        cues(f"slot {i} " + ("open" if i % 2 == 0 else "close"), t)
        for i, t in enumerate(tokens)
    )
    return View(x, h, rows, tokens)


def test_lookup_and_geometry():
    v = fixture()
    k = Table(v.cues, 0)
    g = k.lookup(v.cues)
    assert np.allclose(g, g.T) and np.allclose(np.diag(g), 1)
    assert np.array_equal(k.lookup([cues("unseen", [338])]), np.zeros((1, len(v))))
    assert (4, 1, 1) in v.cues[0][0]
    assert len(join(v, v)) == 2 * len(v)
    assert len(Memory(v, "pruned").removed) > 0
    assert len(Memory(v, "joint").tables[0].index) > 0


@pytest.mark.parametrize(
    "kind", ["joint", "unpaired", "pruned", "compact", "lexical", "additive"]
)
def test_single_example_independence(kind):
    v = fixture()
    m = Memory(v, kind)
    assert np.array_equal(np.sign(m.evidence(v)[0]), targets(len(v)))
    assert np.allclose(m.evidence(v.take([7]))[0], m.evidence(v)[0][7:8])
    axis = np.arange(12, dtype=float) / 2
    h, z, g = m.read(v, axis, 0.12)
    assert np.all(
        np.linalg.norm(h - v.last, axis=1) <= 0.120001 * np.linalg.norm(v.last, axis=1)
    )
    assert np.array_equal(m.read(v, axis, 0.12, ablate="off")[0], v.last)
    assert np.allclose(m.read(v, axis, 0.12, ablate="reverse")[1], -z)
    assert np.all((g <= 1) & (g >= 0))


def test_primal_and_dual_match():
    v = fixture()
    m = Memory(v, "compact")
    x = m.dense(v)
    alpha = solve(x @ x.T, targets(len(v)))
    assert np.allclose(x @ x.T @ alpha, m.evidence(v)[0])
    assert m.x is None and m.alpha is None and not m.tables


def test_minimum_change_and_cap():
    x = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    axis = np.array([0.0, 1.0, 0.0])
    y = intervene(x, axis, np.array([0.01, 3.0]), np.ones(2), 0.12)
    assert np.allclose(y @ axis, [0.01, 0.24])
    assert np.array_equal(y[:, 0], x[:, 0])
    with pytest.raises(ValueError):
        intervene(x, np.zeros(3), np.ones(2), np.ones(2), 0.1)


def test_preserve_on_old_loss():
    before = np.array([1.0, -1.0, 1.0, 1.0])
    assert authorize(before, targets(4), 2)["accepted"]
    r = authorize(before, np.array([-1.0, -1.0, 1.0, -1.0]), 2)
    assert not r["accepted"] and r["lost"] == 1
    assert not authorize(before, before, 2)["accepted"]


def batches(start, count):
    return [
        (f"{i} red answer", f"{i} blue answer") for i in range(start, start + count)
    ]


def check(prompt, y):
    return y in prompt.split()


@pytest.mark.parametrize("site", ["readout", "block", "direct"])
def test_pytorch_native_and_rollback(tmp_path, site):
    pytest.importorskip("torch")
    from test_generative import tiny

    model = tiny(tmp_path)
    with DynamicEngram(
        model, backend="hf", device="cpu", labels=("red", "blue"), site=site
    ) as e:
        queries = batches(37, 1)[0]
        v = e._view(queries)
        base = e.predict(queries)
        init = e._net.fold.identifier()
        h, rel = e._block(v, np.zeros(2))
        assert np.allclose(h, v.last, atol=1.0e-5) and not rel.any()
        h, rel = e._block(v, np.array([0.2, -0.2]))
        assert np.any(rel > 0) and np.all(rel <= 0.12001)
        assert e.predict(queries) == base
        assert not e._net.net.model.layers[-1]._forward_pre_hooks
        for bad in (lambda p, y: True, lambda p, y: False, lambda p, y: 1):
            with pytest.raises(ValueError):
                e.teach(batches(0, 10), checks=batches(15, 3), verify=bad)
        assert not e._events
        with pytest.raises(ValueError):
            e.teach(batches(0, 10), checks=batches(9, 3), verify=check)
        report = e.teach(
            batches(0, 10), checks=batches(15, 4), verify=check, retain_evidence=True
        )
        assert report["version"] == 1
        result = e.predict(queries, trace=True)
        if site == "direct":
            assert report["action"] == "joint"
            assert result["source"] == "memory" and result["before"] == result["after"]
            assert result["decision"] == result["memory"] and not any(
                result["relative"]
            )
        else:
            assert result["source"] == "model" and result["after"] == result["decision"]
        assert max(result["relative"]) <= 0.12001 and e._net.fold.identifier() == init
        with pytest.raises(ValueError):
            e.teach(batches(0, 10), checks=batches(20, 4), verify=check)
        p = e.save(tmp_path / "bank.json")
        with pytest.raises(FileExistsError):
            e.save(p)
        assert e.rollback(verify=check) == 0
        assert e.predict(queries) == base
        with pytest.raises(ValueError):
            e.restore(p, verify=lambda p, y: False)
        assert not e._events
        assert e.restore(p, verify=check) == 1
        assert e.predict(queries) == result["answers"]
        assert e.rollback(verify=check) == 0
        data = json.loads(p.read_bytes())
        data["record"]["events"][0]["teach"][0][0] = "tamper"
        p.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            e.restore(p, verify=check)
    with pytest.raises(RuntimeError):
        e.predict(queries)


def test_transfer_new_receiver_rejects_old_answer(tmp_path):
    pytest.importorskip("torch")
    from test_generative import tiny

    path = tiny(tmp_path)

    def receiver():
        return DynamicEngram(
            path, backend="hf", device="cpu", labels=("red", "blue"), site="readout"
        )

    def inverse(s, label):
        return not check(s, label)

    checks = [p[::-1] for p in batches(25, 5)]
    with receiver() as source, receiver() as student:
        source.teach(
            batches(0, 12), checks=batches(13, 6), verify=check, retain_evidence=True
        )
        # A random tiny model can miss an unseen answer. Capture its actual
        # behavior before transfer to detect any cross-session mutation.
        probe = [t for pair in batches(38, 11) for t in pair]
        source_before = source.predict(probe, trace=True)
        student_before = student.predict(probe, trace=True)
        with pytest.raises(ValueError):
            student.inherit(source, mode="answers", checks=checks, verify=inverse)
        with pytest.raises(ValueError):
            student.inherit(source, events=[1, 1], checks=checks, verify=inverse)
        assert not student._events
        result = student.inherit(source, checks=checks, verify=inverse, events=[1])
        assert result["transferred"] == "relations" and result["source_events"] == [1]
        assert result["action"] != "preserve"
        assert student.predict(batches(48, 1)[0]) == ["blue", "red"]
        assert source.predict(probe, trace=True) == source_before
        assert source._events[0]["teach"] == batches(0, 12)
        assert student._events[0]["teach"] == [p[::-1] for p in batches(0, 12)]
        assert student.rollback(verify=inverse) == 0
        assert student.predict(probe, trace=True) == student_before
        assert source.predict(probe, trace=True) == source_before
