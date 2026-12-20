import json
from pathlib import Path
import numpy as np
import pytest
from origami import Intrinsic, Desk, Evidence
from origami.intrinsic import Observation
from origami.intrinsic.geometry import Direction, tune, contrast
from origami.intrinsic.native import similarities
import origami.intrinsic as api

D = Desk("I need directions", "Show the way", "Order flowers")


def test_isolation():
    a = Evidence().put("a", D)
    b = a.put("a", D.reverse()).put("b", D)
    assert a.resolve("a") == D and a.resolve("b") is None
    assert b.resolve("a").reverse() == D
    assert b.without("b").resolve("b") is None
    with pytest.raises(ValueError):
        Evidence((("a", D), ("a", D)))
    with pytest.raises(TypeError):
        Evidence([])


def test_independent():
    v = np.random.default_rng(7).normal(size=(7, 3, 15, 12))
    y = similarities(v)
    assert np.allclose(y[:2], similarities(v[:2]))
    assert np.allclose(y[:, ::-1], similarities(v[:, [0, 2, 1]]))
    for name in ("linear", "relative", "angular", "saturated"):
        assert np.allclose(contrast(y, name), -contrast(y[:, ::-1], name))


@pytest.mark.parametrize("method", ["inverse", "ridge", "single"])
def test_only_joint_feedback(method):
    r = np.random.default_rng(7131)
    a = r.normal(0, 0.05, (256, 2, 2, 15))
    bits = r.choice([-1, 1], (256, 2))
    a[:, :, 1, 7] = 0.8 * bits
    y = bits.prod(1)
    d, grid = tune(a[:128], y[:128], a[128:192], y[128:192], method)
    assert len(grid) == (15 if method == "single" else 64)
    assert (np.prod(d.project(a[192:]), axis=1) * y[192:] > 0).all()


def test_reliability():
    assert Observation("visible", 0, (" Yes", " No"), (3, -3)).reliable_form
    for words, m in [
        ((" Yes", " Yes"), (3, 3)),
        (("banana", "No"), (3, -3)),
        (("Yes", "No"), (0.5, -3)),
        (("Yes", "No"), (-2, 2)),
    ]:
        assert not Observation("visible", 0, words, m).reliable_form


class Stub:
    work = {"emissions": 0}

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.engine = self.tok = self

    def decode(self, i):
        return [" No", " Yes"][i[0]]

    def frame(self, *args):
        return args

    def emit(self, *args):
        self.work["emissions"] += 2
        return np.array([[i, 0, 4 * i - 2] for i in next(self.outputs)])


def launch(seq):
    client = object.__new__(Intrinsic)
    client._r = Stub(seq)
    client._writers = {}
    client.measure = lambda *a: dict(projection=[0.8, -0.7])
    return client


def test_adaptive():
    a = launch([(1, 0)])
    assert a.compare(D, D, mode="adaptive").action == "preserve"
    assert a.compare("missing", D).work["emissions"] == 0
    assert a.compare(Desk("x", "y", "Y"), D).action == "need_evidence"
    a = launch([(0, 0), (1, 1), (1, 0)])
    result = a.compare(D, D, mode="adaptive")
    assert result.action == "retry" and result.answer == "Yes"
    assert result.work["emissions"] == 6
    assert launch([(1, 1)] * 3).compare(D, D, mode="adaptive").action == "abstain"
    a.close()
    with pytest.raises(RuntimeError):
        a.compare(D, D)


@pytest.mark.parametrize("m", ["smol", "lfm"])
@pytest.mark.skipif(not __import__("os").getenv("ORIGAMI_PROFILE_DIR"), reason="optional RC1 calibration pack")
def test_bundle(m):
    with np.load(
        Path(__import__("os").environ["ORIGAMI_PROFILE_DIR"]) / f"{m}.npz", allow_pickle=False
    ) as p:
        assert len(str(p["fingerprint"])) == 64
        for k in ["writer", "context"]:
            assert p[k].shape == (2, 2048)
            assert np.max(np.linalg.norm(p[k], axis=1)) <= 1.6001
        Direction(**json.loads(str(p["direction"])))
