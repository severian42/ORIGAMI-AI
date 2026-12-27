"""Representation-only fits, independent composition, exact hook cleanup and replay."""

import numpy as np
import pytest
from origami import LatentComposer
from origami.evolve.attention70 import unrotate
from origami.evolve.latent70 import _packed, fit_axes


def test_recover_paired_continuous_subspace():
    rng = np.random.default_rng(705)
    x = rng.normal(size=(42, 4))
    noise = rng.normal(size=(84, 5))
    z = np.column_stack([np.repeat(x, 2, axis=0), noise])
    skill, e = fit_axes(z, 4, 0.03)
    assert len(e) == 4
    values = skill.project(z)
    assert np.mean(np.linalg.norm(values[::2] - values[1::2], axis=1)) < 0.01
    assert np.linalg.matrix_rank(values) == 4
    swapped = z.reshape(-1, 2, 9)[:, ::-1].reshape(-1, 9)
    v = fit_axes(swapped, 4, 0.03)[0].project(z)
    np.testing.assert_allclose(v @ v.T, values @ values.T, atol=2e-5)
    with pytest.raises(ValueError):
        fit_axes(np.ones_like(z), 4, 0.03)
    with pytest.raises(ValueError):
        fit_axes(z[1:], 4, 0.03)
    with pytest.raises(ValueError):
        fit_axes(z * float("nan"), 4, 0.03)


def test_native_rotation_identity():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(4, 3, 64))
    pos = [2, 13, 21]
    native = unrotate(z, pos, 10000.0)
    back = unrotate(native, [-i for i in pos], 10000.0)
    np.testing.assert_allclose(back, z, atol=5e-7)
    a, b = rng.normal(size=(2, 6, 3))
    t = _packed([a, b], 8)
    np.testing.assert_allclose(2 * t @ t.T, a @ a.T + b @ b.T, atol=3e-6)
    with pytest.raises(ValueError):
        _packed([a, b], 6)


def test_skill_scope_and_replay(tmp_path):
    from test_generative import tiny

    path = tiny(tmp_path)
    pairs = [(f"red {i}", f"blue {i}") for i in range(10)]
    verify = lambda a, b: a.split()[-1] == b.split()[-1]
    dest = tmp_path / "private.safetensors"
    with LatentComposer(path, backend="hf", device="cpu") as m:
        assert (
            m.calibrate()["action"] == "abstain"
        )  # No supported range on the tiny model.
        bad = [(pairs[0][0], pairs[0][0])] + pairs[1:]
        with pytest.raises(ValueError):
            m.fit("x", bad, verify=verify)
        with pytest.raises(ValueError):
            m.fit("x", pairs, verify=lambda *_: False)
        assert not m.skills
        m.fit("x", pairs, verify=verify)
        v = m.encode("x", ["red 30", "blue 31"])
        assert m.save_skill("x", dest)
        with pytest.raises(ValueError):
            m.fit("x", pairs, verify=verify)
        with pytest.raises(FileExistsError):
            m.save_skill("x", dest)
        assert b"red 1" not in dest.read_bytes()
        m.fit("y", [(f"answer {i}", f"more {i}") for i in range(10)], verify=verify)
        np.testing.assert_array_equal(m.encode("x", ["red 30", "blue 31"]), v)
        q = {"x": "red 22", "y": "more 21"}
        records = {"red": q, "blue": dict(x="blue 22", y="answer 21")}
        assert m.compose(q, records)["action"] == "abstain"
        with pytest.raises(ValueError):
            m.compose(q, {"red": q})
        with pytest.raises(ValueError):
            m.compose(q, records, min_gap=np.nan)
        m.remove("x")
        with pytest.raises(ValueError):
            m.compose(q, records)
        m.load_skill("x", dest)
        np.testing.assert_array_equal(m.encode("x", ["red 30", "blue 31"]), v)
        m.remove("x")
        b = bytearray(dest.read_bytes())
        b[-1] ^= 1
        dest.write_bytes(b)
        with pytest.raises(ValueError):
            m.load_skill("x", dest)
        assert m.skills == ("y",)
    with pytest.raises(RuntimeError):
        m.encode("x", ["more"])


def test_real_forward_and_atomic_cleanup(tmp_path, monkeypatch):
    from test_generative import tiny

    path = tiny(tmp_path)
    import torch

    with LatentComposer(path, backend="hf", device="cpu") as m:
        lens = m._r
        before = {k: v.detach().clone() for k, v in m._n.net.named_parameters()}
        names = ["red", "blue"]
        q = np.eye(2, 7, dtype="f")
        k = np.stack([q, q])
        raw, h0 = lens.read(names, q, k, ())
        modified, h = lens.read(names, q, k, (0, 1))
        assert not np.allclose(h0, h)
        assert modified["max_query"] < 6.6 and modified["max_key"] < 55
        with pytest.raises(ValueError):
            lens.read(names, 2 * q, k, (1,))
        with pytest.raises(ValueError):
            lens.read(["red", "red"], q, k, (1,))
        with pytest.raises(ValueError):
            lens.read(["blue", "<unk>"], q, k, (1,))

        def fail(*args, **kw):
            raise RuntimeError("injected failure")

        with monkeypatch.context() as patch:
            patch.setattr(lens.m.layers[-1].self_attn.v_proj, "forward", fail)
            with pytest.raises(RuntimeError, match="injected failure"):
                lens.read(names, q, k, (0, 1))
        for layer in lens.m.layers:
            for p in [layer.self_attn.q_proj, layer.self_attn.k_proj]:
                assert not p._forward_hooks
        after, h1 = lens.read(names, q, k, ())
        assert raw == after
        np.testing.assert_array_equal(h1, h0)
        assert all(torch.equal(t, before[k]) for k, t in m._n.net.named_parameters())


def test_external_control_has_no_template_and_abstains_on_ties(tmp_path):
    from test_generative import tiny

    with LatentComposer(tiny(tmp_path), backend="hf", device="cpu") as m:
        for name in ["intent", "service"]:
            x = [(f"red {i}", f"blue {i}") for i in range(9)]
            verified = set(x)
            m.fit(name, x, verify=lambda a, b: (a, b) in verified)
        q = {"intent": "red 1", "service": "blue 8"}
        rows = {
            "Open a ticket": q,
            "Close a case": dict(intent="blue 3", service="red 4"),
        }
        assert m.match(q, rows)["answer"] == "Open a ticket"
        assert m.match(q, rows, min_gap=2.1)["action"] == "abstain"
        assert m.match(q, {"First": q, "Second": q})["action"] == "abstain"
        assert m.compose(q, rows)["reason"] == "uncalibrated receiver"


def test_padding_does_not_corrupt_valid_states():
    from origami.evolve.attention70 import _hf_padded, _hf_pool
    from origami.evolve.residual68 import pool

    np.testing.assert_array_equal(
        _hf_padded([[7], [1, 2, 3]]), [[7, 7, 7], [1, 2, 3]]
    )
    hidden = np.arange(24, dtype="f").reshape(2, 3, 4)
    expected = pool(hidden.copy(), [1, 3])
    hidden[0, 1:] = np.nan
    np.testing.assert_allclose(_hf_pool(hidden, [1, 3]), expected)
    hidden[0, 0] = np.inf
    with pytest.raises(ValueError):
        _hf_pool(hidden, [1, 3])
