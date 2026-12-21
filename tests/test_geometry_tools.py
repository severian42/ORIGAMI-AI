"""Receiver-specific transfer, deployment costs and negative controls."""

from dataclasses import replace
import numpy as np
import pytest
import origami as o


@pytest.mark.parametrize("bits", [1, 3, 5, 8])
def test_lookup_packing(bits):
    g = np.random.default_rng(700)
    keys = g.normal(size=(257, 12))
    q = g.normal(size=(31, 12))
    codec = o.SalienceQuantizer(bits=bits, n_subspaces=3, max_iter=3)
    with pytest.raises(ValueError):
        codec.encode(keys)
    codec.fit(keys, np.arange(len(keys)))
    packet = codec.pack(keys)
    assert len(packet.payload) == (257 * 3 * bits + 7) // 8
    assert codec.codebook_bytes == 12 * (1 << bits) * 4
    assert np.array_equal(codec.unpack(packet), codec.quantize_dequantize(keys))
    assert np.allclose(codec.scores(q, packet), q @ codec.unpack(packet).T)
    report = codec.evaluate_functional_vs_geometric(q, keys, values=keys[:, :3])
    assert report["queries"] == 31 and report["relative_output_error"] >= 0
    with pytest.raises(ValueError):
        codec.unpack(replace(packet, payload=b""))
    if bits != 8:
        with pytest.raises(ValueError):
            codec.unpack(replace(packet, payload=packet.payload[:-1] + bytes([255])))
    codec.fit(keys + 1)
    with pytest.raises(ValueError):
        codec.unpack(packet)


def test_repeat_keys_and_invalid_codes():
    x = np.ones((32, 8))
    q = o.SalienceQuantizer(min_cell_mass=0.04).fit(x)
    r = q.evaluate_functional_vs_geometric(x, x)
    assert r["tied_maxima"] == 32 and not r["mass_target_met"]
    assert r["geometric_dot_r2"] is None and r["other_queries"] == 0
    assert r["top1_fractional"] == 1 / 32 and r["other_top1_fractional"] is None
    for arr in (np.zeros(32), np.ones(31), np.full(32, np.nan), -np.ones(32)):
        with pytest.raises(ValueError):
            q.fit(x, arr)
    for bad in ([[0, -1]], [[0, 8]], [[0.0, 1.0]], [[0]]):
        with pytest.raises(ValueError):
            q.decode(bad)


def test_first_token_failure():
    k = np.eye(8)
    q = o.SalienceQuantizer(bits=1, n_subspaces=1).fit(k, [1000] + [1] * 7)
    r = q.evaluate_functional_vs_geometric(k, k, values=k)
    assert r["first_key_share"] == 0.125 and r["other_queries"] == 7
    # One tie group of seven keys includes the first key. The remaining
    # non-first singleton gets full credit, six receive 1/7 each.
    assert r["other_top1_fractional"] == pytest.approx((1 + 6 / 7) / 7)


def test_supervised_interaction_and_isolation():
    g = np.random.default_rng(21)
    x, z = g.normal(size=(2, 200, 4))
    y = x[:, 1] * z[:, 2] + 0.4 * x[:, 3]
    args = dict(
        split=["fit"] * 120 + ["tune"] * 40 + ["test"] * 40,
        groups=list(map(str, range(200))),
        rank=2,
    )
    r = o.xray(x, z, y, **args)
    assert r["gain"] > 0.3 and r["arms"]["full"]["test_mse"] < 0.01
    single = o.xray(x, z, x[:, 3], **args)
    assert abs(single["gain"]) < 0.01
    y[-40:] *= -1
    other = o.xray(x, z, y, **args)
    assert other["selected"] == r["selected"] and other["gain"] < 0
    args["groups"][0] = args["groups"][-1]
    with pytest.raises(ValueError, match="crosses"):
        o.xray(x, z, y, **args)


def test_cross_width_bridge_confirmation():
    g = np.random.default_rng(83)
    x = g.normal(size=(60, 5))
    z = x @ g.normal(size=(5, 8)) + 1
    kw = dict(
        split=["fit"] * 30 + ["tune"] * 10 + ["confirm"] * 10,
        groups=list(map(str, range(50))),
    )
    b = o.fit_bridge(x[:50], z[:50], **kw)
    assert b.accepted and np.max(abs(b.transform(x[50:]) - z[50:])) < 0.1
    with pytest.raises(ValueError):
        b.transform(z)
    bad = z[:50].copy()
    bad[40:] = 2 - bad[40:]
    veto = o.fit_bridge(x[:50], bad, **kw)
    assert not veto.accepted and veto.method == b.method and veto.transform(x) is None
    assert not o.fit_bridge(x[:50], x[:50], **kw).accepted
    kw["groups"][-1] = "0"
    with pytest.raises(ValueError):
        o.fit_bridge(x[:50], z[:50], **kw)


def test_group_screen_rejects_shared_offsets_without_correspondence():
    g = np.random.default_rng(27)
    # Both views identify each group perfectly. Only the clean pairing
    # recovers changes inside each group.
    group = np.repeat(g.normal(size=(36, 4)), 4, axis=0)
    x = group + g.normal(size=group.shape) * 0.03
    y = x @ g.normal(size=(4, 7))
    labels = [str(i // 4) for i in range(len(x))]
    split = ["fit"] * 80 + ["tune"] * 32 + ["confirm"] * 32
    right = o.fit_bridge(x, y, split=split, groups=labels)
    assert right.accepted
    for i in range(0, 80, 4):
        g.shuffle(y[i : i + 4])
    wrong = o.fit_bridge(x, y, split=split, groups=labels)
    assert not wrong.report["pairing"]["passed"] and not wrong.accepted
