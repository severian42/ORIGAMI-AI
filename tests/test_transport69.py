"""Check the actual residual edits, calibration isolation, guards and cleanup."""

import numpy as np
import pytest
from origami import InvariantConsolidator, RelationalTransport
from origami.evolve.ports69 import learn, edit, verify_move


def test_error_after_previous_write_controls_next_direction():
    basis = np.eye(3)
    x = basis[[0, 2, 1, 2, 0, 2, 1, 2]]
    delta, gap = learn(x, 0.5)
    np.testing.assert_allclose(gap, np.sqrt(2))
    first = edit(x[1::2], delta[[0, 1, 0, 1]])
    np.testing.assert_allclose(verify_move(x[1::2], first, 0.5), 0.485)
    x[1::2] = first
    correction, next_gap = learn(x, 0.5)
    assert max(next_gap) < min(gap) and not np.allclose(delta, correction)
    x[1::2] = x[::2]
    assert not learn(x, 0.25)[0].any()
    with pytest.raises(ValueError):
        learn(np.zeros((4, 3)), 0.4)
    with pytest.raises(ValueError):
        verify_move(basis, basis * 2, 0.5)
    with pytest.raises(ValueError):
        verify_move(basis, basis * np.nan, 0.5)


def tiny_source(path):
    from test_generative import tiny

    return InvariantConsolidator(
        tiny(path), backend="hf", device="cpu", guard="off", labels=("red", "blue")
    )


def test_scope_and_fresh_checks(tmp_path):
    with tiny_source(tmp_path) as m:
        for options in (
            dict(codes=("0", "1")),
            dict(codes=("0", "0")),
            dict(codes=("red green", "blue")),
            dict(sites=(0,)),
            dict(sites=(1, 1)),
            dict(sites=(1, 2)),
            dict(cap=float("nan")),
        ):
            with pytest.raises(ValueError):
                RelationalTransport(m, **{"sites": (1,), **options})
        p = RelationalTransport(m, sites=(1,))
        q = "answer {} more {} answer"
        t = ["red", "blue"]
        with pytest.raises(RuntimeError):
            p.read([(q, t)])
        with pytest.raises(ValueError):
            p.fit(["red", "red"])
        report = p.fit(["red", "blue"])
        assert report["parameters"] == 64
        for bad in (
            [],
            [("{}", ["red"])],
            [(q, ["other", "blue"])],
            [(q, ["red"])],
            [(q, t), ("{} more", ["red"])],
        ):
            with pytest.raises(ValueError):
                p.read(bad)
        assert p.compose(q, t)["action"] == "abstain"
        assert p.check(q, verify=lambda *_: False)["correct"] == 0

        def examples(i, n):
            return [(f"red {j}", f"blue {j}") for j in range(i, i + n)]

        m.teach(
            examples(0, 8), checks=examples(8, 2), verify=lambda x, y: x.startswith(y)
        )
        assert p.compose(q, t, require_check=True)["action"] == "abstain"
        assert p.check(q, verify=lambda *_: True)["total"] == 4
        assert p.compose(q, t, require_check=True)["action"] == "internal"
        assert p.compose(q, t, require_check=True, mode="text")["action"] == "abstain"
        assert p.compose(q, t, min_margin=1e8)["action"] == "abstain"
        assert p.compose(q, t, version=0)["action"] == "abstain"
        with pytest.raises(ValueError):
            p.compose(q, t, min_margin=-1)
        assert not p.check(q, verify=lambda *_: False)["passed"]
        assert p.compose(q, t, require_check=True)["action"] == "abstain"
        p.check(q, verify=lambda *_: True)
        p.fit(["more", "blue"])
        assert p.compose(q, t, require_check=True)["action"] == "abstain"
    with pytest.raises(RuntimeError):
        p.read([(q, t)])


def test_native_hidden_states_and_failed_hook_restore(tmp_path, monkeypatch):
    with tiny_source(tmp_path) as m:
        import torch

        p = RelationalTransport(m, sites=(1,))
        p.fit(["red", "blue"])
        model = m._layer.n.net
        before = {k: t.detach().clone() for k, t in model.named_parameters()}
        rows = [("answer {} more {} answer", ["red", "blue"])]
        raw, h0 = p._read(rows, mode="blank")
        with torch.inference_mode(), m._layer.n._original():
            ids = m._layer.n.tok.encode(
                "answer 0 more 0 answer", add_special_tokens=False
            )
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
            assert [logits.argmax().item()] == raw["ids"]
            assert np.isclose(
                torch.log_softmax(logits, 0).max().item(), raw["log_probability"][0]
            )
        info, h1 = p._read(rows)
        assert not np.allclose(h0, h1)
        assert len(info["changes"][1]) == 2
        assert not np.allclose(p._read(rows, mode="reverse")[1], h1)
        assert p.read(rows, mode="blank") == raw
        layer = m._layer.m.layers[1]

        def fail(*args, **kw):
            raise RuntimeError("intentional")

        with monkeypatch.context() as patch:
            patch.setattr(layer, "forward", fail)
            with pytest.raises(RuntimeError, match="intentional"):
                p.read(rows)
        assert not layer._forward_pre_hooks
        assert p.read(rows, mode="blank") == raw
        assert all(torch.equal(t, before[k]) for k, t in model.named_parameters())


def test_select_fails_closed_on_invalid_or_exhausted_candidates(tmp_path):
    with tiny_source(tmp_path) as m:
        port = RelationalTransport(m, sites=(1,))
        port.fit(["red", "blue"])
        for bad in ([], ["no operands"], ["{} more"] * 2, ["{} more", "{} {} more"]):
            with pytest.raises(ValueError):
                port.select(bad, verify=lambda *_: True)
        candidates = ["answer {} more", "more {} answer"]
        calls = []

        def reject(labels, token):
            calls.append((labels, token))
            return False

        decision = port.select(candidates, verify=reject)
        assert decision["template"] is None and decision["action"] == "abstain"
        assert len(calls) == 4
        assert (
            port.select(candidates, verify=lambda *_: True)["template"] == candidates[0]
        )
        assert port._verified
        port.fit(["1", "2"])
        assert not port._verified
