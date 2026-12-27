"""Consequence measurement, bounded decisions and independent replay."""

import json
from dataclasses import asdict
import numpy as np
import pytest
from origami import Consequence, ConsequenceVerifier
from origami.evolve.consequence import _search, _discover, _DEFAULT, _banks
from origami.evolve.consequence_reader import features


def _fixture():
    values = []
    for key, a, b in (("a", 1, 1), ("b", -2, 2), ("c", 0.1, 0.1)):
        values.append(
            dict(
                probe=asdict(Consequence(key, "yes " + key, "no " + key)),
                features=[[a] * 4, [b] * 4],
                raw=[[0, 0, [0], [0]]] * 2,
            )
        )
    return dict(bank=_DEFAULT.tolist(), statements=["left", "right"], options=values)


def test_response_involutions():
    seq = [3.0, -1.0, [1.0, -3.0], [4.0], [2.0, 4.0], [1.0, -2.0]]
    z = features(seq, ["blue sky", "blue", "green"])
    assert z == [2.0, -5.0, 7.0, 0.5]
    idx = [1, 0, 3, 2, 5, 4]
    assert features([seq[i] for i in idx], ["blue sky", "green", "blue"]) == [
        -x for x in z
    ]
    X = np.tile([z, [-x for x in z]], (4, 1))
    assert np.all(X[0] @ _banks(X, np.array([1.0, 0.0] * 4)) > 0)


def test_fail_closed():
    p = _fixture()
    for obs in ((True, True), (False, None), (None, None)):
        a = _search(p, lambda *x: obs, 10, "adaptive")
        assert a["spent"] == 3 and a["witness"] is None
    assert _search(p, lambda *x: pytest.fail(), 0, "static")["steps"] == []
    for bad in ((0, 1), (True,), None, ("a", "b"), np.array([1, 0])):
        with pytest.raises(ValueError):
            _search(p, lambda *x: bad, 1, "adaptive")
    with pytest.raises(ValueError):
        _search(p, lambda *x: None, True, "adaptive")
    with pytest.raises(ValueError):
        _search(dict(p, statements=["x", "x"]), lambda *x: (True, False), 1, "adaptive")
    for k in ("", "x\n", "a\tb"):
        with pytest.raises(ValueError):
            Consequence(k, "a", "b")
    with pytest.raises(ValueError):
        Consequence("k", "a", "A")


def test_prioritize_and_charge():
    p = _fixture()
    found = _search(p, lambda l, r, q: (q.key != "b", True), 1, "adaptive")
    assert found["witness"] == "b" and found["steps"][0]["prediction"] == [False, True]
    p["options"][1]["probe"]["cost"] = 3
    result = _search(p, lambda *x: (True, True), 2, "adaptive")
    assert result["witness"] is None and result["spent"] == 2
    assert result["steps"][0]["weights"] != result["steps"][1]["weights"]


def test_construct_integer_witness():
    p = _fixture()
    for t in range(1, 31):

        def observe(l, r, q, x):
            assert q.key == "b"
            return x >= t, x > t

        found = _discover(p, observe, 5, 0, 31, "adaptive")
        assert found["witness"] == ["b", t] and found["spent"] <= 5
    a = _discover(p, lambda *x: (None, True), 10, 0, 31, "adaptive")
    assert a["witness"] is None and a["spent"] == 3
    assert _discover(p, lambda *x: (True, True), 2, 0, 31, "adaptive")["spent"] == 2
    with pytest.raises(ValueError):
        _discover(p, lambda *x: None, 5, 5, 6, "adaptive")


def test_hf_raw_and_replay(tmp_path):
    from test_generative import tiny

    path = tiny(tmp_path)
    import torch

    q = Consequence("probe", "red more", "blue")
    with ConsequenceVerifier(
        path, backend="hf", device="cpu", labels=("red", "blue")
    ) as r:

        def observe(l, s, probe):
            return False, True

        record = r.verify("red", "green", [q], observe)
        preview = r.preview("red", "green", [q])["proposal"]
        assert preview["key"] == record["steps"][0]["key"] and "observed" not in preview
        assert r.preview("red", "green", [q], budget=0)["proposal"] is None
        with pytest.raises(ValueError):
            r.verify("red", "green", [q], observe, budget=-1)
        assert record["spent"] == 1 and record["panel"]["work"]["sequences"] == 12
        raw = record["panel"]["options"][0]["raw"][0]
        n = r._engine
        # Independent full forward for each continuation token on its unpadded prefix.
        with n._original(), torch.inference_mode():
            encode = lambda s: n.tok.encode(s, add_special_tokens=False)
            p = encode("red As a result,")
            for i, tok in enumerate(encode(" red more")):
                got = (
                    n.net(input_ids=torch.tensor([p]))
                    .logits[0, -1]
                    .float()
                    .log_softmax(0)[tok]
                    .item()
                )
                assert abs(got - raw[2][i]) < 2e-5
                p.append(tok)
        assert r.replay(json.loads(json.dumps(record)), observe)
        with pytest.raises(ValueError):
            r.replay(record, lambda *args: (True, True))
        record["steps"][0]["observed"] = [True, True]
        with pytest.raises(ValueError):
            r.replay(record, lambda *args: pytest.fail())

        def check(l, s, probe, x):
            return x >= 7, x >= 8

        ordered = r.discover("red", "green", [q], check)
        assert ordered["witness"] == ["probe", 7] and r.replay(ordered, check)
        with pytest.raises(ValueError):
            r.measure("red", "blue", [q, q])
        with pytest.raises(ValueError):
            r.calibrate([("red", q, True)] * 8)
        before = r.calibrate([(str(i), q, i % 2 == 1) for i in range(8)])
        with pytest.raises(ValueError, match="calibration"):
            r.replay(ordered, lambda *args: pytest.fail())
        assert before["work"]["sequences"] == 48
    with pytest.raises(RuntimeError):
        r.measure("red", "green", [q])


def test_boundary_snapshots():
    capture = ConsequenceVerifier.capture_boundaries
    p = _fixture()
    qs = [Consequence(**r["probe"]) for r in p["options"]]
    for t in range(1, 32):
        snapshot = capture("left", qs, lambda l, q, x: x >= t, budget=18)
        assert snapshot["spent"] <= 18
        for change in (-1, 0, 1):

            def observe(l, r, q, x):
                return x >= t, x >= t + (change if q.key == "a" else 0)

            result = _discover(p, observe, 6, 0, 31, "adaptive", snapshot)
            assert result["witness"] == (["a", min(t, t + change)] if change else None)
            assert result["spent"] <= 6
    for bad in (lambda *args: None, lambda *args: True, lambda *args: False):
        with pytest.raises(ValueError):
            capture("left", qs, bad, budget=18)
    with pytest.raises(ValueError):
        capture("left", qs, lambda *x: pytest.fail(), budget=17)
    with pytest.raises(ValueError, match="Stale"):
        _discover(p, lambda *x: (False, True), 6, 0, 31, "adaptive", snapshot)
    for bad in (
        dict(snapshot, reference="other"),
        dict(snapshot, limits={}),
        dict(snapshot, history=[]),
    ):
        with pytest.raises(ValueError):
            _discover(p, lambda *x: pytest.fail(), 6, 0, 31, "adaptive", bad)
