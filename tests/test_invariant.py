"""Layout learning, order equivariance, receipt arithmetic and one real tiny CPU run."""

from collections import Counter
from copy import deepcopy
import json
import os
import random

import numpy as np
import pytest

from origami import RSI, EvolveConfig
from origami.evolve import FormatCase, format_rows, validate_report
from origami.evolve.invariant import FormatBatches, components, joint_audit
from origami.evolve.tasks import example_spec
from origami.evolve.evidence import extra_reasons


def test_binary_cli_compile_and_hold_out(tmp_path):
    from origami.cli import main

    spec = example_spec()
    task = RSI.invariant(**spec)
    t = task.lesson()
    assert len(t["lessons"]) == 4 * len(RSI.binary(**spec).lesson()["lessons"])
    assert t["settings"]["format_objective"] == "relational"
    assert {x["pair"].split("~")[1] for x in t["lessons"]} == {
        "lines",
        "inline",
        "list",
        "short",
    }
    with pytest.raises(ValueError):
        RSI.invariant(**spec, teaching_layouts=["last", "inline"])
    with pytest.raises(ValueError):
        RSI.invariant(**spec, layouts=["last"])
    doc = tmp_path / "job.json"
    doc.write_text(
        json.dumps(dict(spec, teaching_layouts=["lines", "inline", "list", "short"]))
    )
    assert RSI.from_json(doc).lesson() == t
    assert main(["rsi", "inspect", str(doc)]) == 0


def test_blind_renderer_reversal_and_sampler():
    cases = [
        FormatCase(str(i), f"record {i}", "which?", ("on", "off"), i % 2)
        for i in range(8)
    ]
    rows = format_rows(cases)
    assert [r["answer"] for r in rows[:4]] == ["A", "B", "A", "B"]
    encoded = [(None, None, r["answer"], r["pair"]) for r in rows]
    pairs = [encoded[i : i + 2] for i in range(0, len(encoded), 2)]
    for mode in ("random", "augment", "relational", "consistency", "worst"):
        cfg = EvolveConfig(
            format_objective=mode, batch=8, rehearsal="paired", candidates=0
        )
        g = FormatBatches(pairs, cfg, random.Random(123))
        used = Counter()
        for _ in range(8):
            batch, n = g.draw()
            assert n == 4 and len(batch) == 8
            ids = [x[3] for x in batch[::2]]
            used.update(ids)
            if mode != "random":
                for a, b in zip(ids[::2], ids[1::2]):
                    assert a != b and a.split("~")[0] == b.split("~")[0]
        assert set(used.values()) == {1} and len(used) == 32
    with pytest.raises(ValueError):
        FormatBatches(pairs[:-1], cfg, None)
    with pytest.raises(ValueError):
        FormatBatches([[*reversed(pairs[0])]] + pairs[1:], cfg, None)
    with pytest.raises(ValueError):
        format_rows(cases, ["lines", "lines"])
    with pytest.raises(ValueError):
        FormatCase("x", "a", "q", ("x", "X"), 0)
    with pytest.raises(ValueError):
        EvolveConfig(
            format_objective="relational", candidates=0, rehearsal="paired", batch=6
        )


def record(name, pair, got):
    return [
        dict(
            panel="target" if name == "primary" else "transfer",
            layout=name,
            pair=pair,
            original=y,
            expected=y,
            candidate=y if got else "X",
            deployed=y if got else "X",
        )
        for y in "AB"
    ]


def test_joint_gate_rejects_disjoint_misses():
    # All views are 75% accurate, but only two cases work in every view.
    rows = sum(
        [
            record(name, str(i), i != skip)
            for name, skip in [("primary", 0), ("other", 1)]
            for i in range(4)
        ],
        [],
    )
    j = joint_audit(rows, ["other"])
    assert j == dict(correct=2, initial=4, pairs=4, lost=2, gained=0, views=2)
    cfg = EvolveConfig(format_objective="augment", rehearsal="paired", candidates=0)
    assert "all-format pair floor" in extra_reasons(dict(format_audit=j), cfg)
    with pytest.raises(ValueError):
        joint_audit(rows[:-1], ["other"])


def test_signed_loss_gradients_and_symmetries():
    torch = pytest.importorskip("torch")
    a = torch.tensor([3.0, -0.8], requires_grad=True)
    b = torch.tensor([3.0, 0.2], requires_grad=True)
    for mode in ["relational", "consistency", "worst", "augment"]:
        terms = components(a, b, mode, "hf")
        loss, mean, bias, drift, weak = terms
        torch.testing.assert_close(mean - bias, weak)
        torch.testing.assert_close(
            loss, components(b.flip(0), a.flip(0), mode, "hf")[0]
        )
        if mode == "relational":
            ga, gb = torch.autograd.grad(loss, (a, b))
            assert ga[1] < gb[1] < ga[0] < 0
            # The well-supported view raises the learning target on the weak view.
            x = torch.tensor([-0.8, -0.8], requires_grad=True)
            old = torch.autograd.grad(
                components(x, torch.tensor([0.2, 0.2]), mode, "hf")[0], x
            )[0]
            assert ga[1] < old[1]


def test_tiny_supervised_and_recount(tmp_path):
    from test_rsi import tiny_case

    t, path, cfg = tiny_case(tmp_path)
    data = t.lesson()
    data["lessons"] = [
        dict(r, prompt=p + " " + r["prompt"], pair=r["pair"] + "~" + p)
        for r in data["lessons"]
        for p in ("red", "green")
    ]
    data["settings"].update(
        cfg,
        rehearsal="paired",
        format_objective="relational",
        candidates=0,
        transfer_guard="stopped",
    )
    lesson = RSI(data, development=t._development, transfer=t._transfer)
    out = tmp_path / "trace"
    result = lesson.run(path, out=out, device="cpu", records=True)
    report = result["report"]
    assert not result["accepted"] and not (out / "skill.safetensors").exists()
    assert report["rounds"][0]["training"]["formats"]["views"] == 2
    assert report["format_audit"]["views"] == 3
    assert lesson.verify_run(out)["integrity"] == "bound"
    for bad in ("signal", "audit"):
        x = deepcopy(report)
        if bad == "signal":
            x["rounds"][0]["training"]["formats"]["signal"] += 1
        else:
            x["format_audit"]["correct"] += 1
        with pytest.raises(ValueError):
            validate_report(x)


@pytest.mark.skipif(
    os.environ.get("ORIGAMI_TEST_METAL") != "1", reason="Requires Metal"
)
def test_tensor_parity():
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    a, b = [2.0, -0.1, 1.1, 0.7], [1.0, 0.2, 0.0, 1.2]
    for mode in ["relational", "consistency", "worst", "augment", "random"]:
        x = torch.tensor(a, requires_grad=True)
        t = components(x, torch.tensor(b), mode, "hf")
        m = components(mx.array(a), mx.array(b), mode, "mlx")
        np.testing.assert_allclose(
            [v.item() for v in m], [v.item() for v in t], atol=2e-6
        )
        actual = mx.grad(lambda y: components(y, mx.array(b), mode, "mlx")[0])(
            mx.array(a)
        )
        np.testing.assert_allclose(
            np.asarray(actual), torch.autograd.grad(t[0], x)[0].numpy(), atol=2e-6
        )


def test_order_readout_partition():
    from origami.evolve import order_readout, format_diagnostics

    margins = np.array([[[3, 1]], [[-1, 1]], [[4, -2]], [[-1, 3]]])
    top = [[[0, 0]], [[1, 0]], [[0, 2]], [[1, 0]]]
    result = format_diagnostics(margins, [0, 0, 0, 1], top)
    assert result == dict(
        cases=4, robust=1, two_read=3, weak_or_wrong=1, position_or_tie=1, other_token=1
    )
    e, b = order_readout(margins)
    ee, bb = order_readout(margins[..., ::-1])
    np.testing.assert_array_equal(ee, -e)
    np.testing.assert_array_equal(bb, b)
    for bad in [[1], [1, np.nan], [3, "4"]]:
        with pytest.raises(ValueError):
            order_readout(bad)
    with pytest.raises(ValueError):
        format_diagnostics(margins, [1], top)
