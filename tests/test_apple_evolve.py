"""Real Metal parity tests. The small random networks never leave the test directory."""

import os
from pathlib import Path

import pytest
import numpy as np

from origami import Evolve, EvolveConfig
from origami.evolve import load_verified, omni_lesson
from origami.learning.generative import encode_rows


def metal():
    if os.environ.get("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Set ORIGAMI_TEST_METAL=1 on an Apple Silicon host")
    pytest.importorskip("mlx.core")


@pytest.mark.parametrize("family", ["Llama", "Mistral", "Qwen2", "Qwen3"])
def test_gold_step(tmp_path, family):
    metal()
    from test_generative import tiny, rows

    root = tiny(tmp_path, family)
    cfg = EvolveConfig(
        depth=2,
        rank=2,
        tokens=6,
        batch=4,
        stop="eos",
        counterfactual=0.3,
        scoped=True,
        selective=True,
    )
    with (
        Evolve(root, config=cfg, device="cpu") as pt,
        Evolve(root, config=cfg, backend="mlx") as ml,
    ):
        weights = {k: v.numpy() for k, v in pt.fold.snapshot().items()}
        ml.fold.restore(weights)
        assert pt.fold.count == ml.fold.count
        data = rows(0)[:4]
        a, b = [encode_rows(m.tok, data, set(), m.cfg, 256) for m in (pt, ml)]
        assert a == b
        assert ml._decode(b) == pt._decode(a)
        for f in ("_features", "_boundary_features"):
            np.testing.assert_allclose(getattr(ml, f)(b), getattr(pt, f)(a), atol=2e-5)
        # Includes unequal lengths, shared answer prefixes and masked response tails.
        a[-1][1].insert(2, 4)
        b[-1][1].insert(2, 4)
        ma, mb = [m._optimizer() for m in (pt, ml)]
        x, y = [m._teacher([r[:2]])[0] for m, r in ((pt, a), (ml, b))]
        np.testing.assert_allclose(x.numpy(), np.asarray(y), atol=2e-5)
        for _ in range(2):
            left = pt._step(a, a[:2], x, None, 2, ma)
            right = ml._step(b, b[:2], y, None, 2, mb)
            np.testing.assert_allclose(left, right, atol=2e-5)
        for k, v in pt.fold.snapshot().items():
            np.testing.assert_allclose(v.numpy(), ml.fold.snapshot()[k], atol=3e-5)
        assert ml.fold.relative() == pytest.approx(pt.fold.relative(), rel=0.002)
        np.testing.assert_allclose(pt._score(a)[0], ml._score(b)[0], atol=5e-5)
        before = ml.fold.identifier()
        ml.fold.contract(0.4)
        assert ml.fold.relative() == pytest.approx(0.4 * pt.fold.relative(), rel=0.002)
        assert ml.fold.identifier() != before
        ml.fold.restore(weights)
        assert ml.fold.relative() == 0
        with pytest.raises(RuntimeError):
            ml.export(tmp_path / "blocked.safetensors")


def test_compiler_parity():
    metal()
    pytest.importorskip("torch")
    from test_compiler import demo, Compiler, adapt

    def run(k):
        c = Compiler.fit(demo(), epochs=4, backend=k)
        return c, adapt(c, [demo(), demo()[::-1]], backend=k, steps=4)

    for a, b in zip(run("torch"), run("mlx")):
        np.testing.assert_allclose(a.weights, b.weights, atol=2e-5)


def test_local_omni(tmp_path):
    metal()
    if not os.environ.get("ORIGAMI_TEST_OMNI"):
        pytest.skip(
            "Supply a local ORIGAMI_TEST_OMNI folder to run the complete exercise"
        )
    from origami.evolve.cli import main
    from origami import from_pretrained, EvidenceSession
    import json

    path = os.environ["ORIGAMI_TEST_OMNI"]
    folder = tmp_path / "audit"
    assert (
        main(
            [
                "run",
                "--model",
                path,
                "--out",
                str(folder),
                "--backend",
                "mlx",
                "--predictions",
            ]
        )
        == 0
    )
    report = folder / "report.json"
    fold = folder / "skill.safetensors"
    assert json.loads(report.read_text())["backend"] == "mlx"
    prompts = [r["prompt"] for r in omni_lesson()["test"]["target"]]
    with load_verified(path, fold, report) as e:
        pred = e.generate(prompts)
        assert pred != e.generate(prompts, original=True)
    with from_pretrained(path) as base:
        scores = base.score_choices(
            "Choose:", [" A", " B", " C", " D", " E", " F", " G", " H"]
        )
        assert len(scores["candidates"]) == 8 and base.work["prefills"] == 1
    with EvidenceSession(path, folder) as session:
        from origami.evolve import omni_prompt

        def cases(prefix, wording):
            return [
                (
                    omni_prompt(
                        f"Inventory {prefix}{i}. {wording} {v}. Return just the depot code."
                    ),
                    label,
                )
                for i in range(8)
                for v, label in (("empty", "RED"), ("full", "BLUE"))
            ]

        groups = [f"barrel{i//2}" for i in range(16)]
        fit = cases("B", "The barrel is")
        session.fit(fit, groups=groups)
        with pytest.raises(ValueError, match="overlapping"):
            session.confirm(fit, groups=groups)
        check = session.confirm(
            cases("S", "The package looks"), groups=[f"box{i//2}" for i in range(16)]
        )
        assert check["n"] == 16 and check["groups"] == 8
        assert len(session.decide(prompts)) == len(prompts)
    raw = bytearray(fold.read_bytes())
    raw[-1] ^= 1
    fold.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        load_verified(path, fold, report)
