"""Curriculum invariants and real training paths. CPU tests need no downloads."""

from copy import deepcopy
import os, random
import numpy as np
import pytest
from origami import EvolveConfig, RSI
from origami.evolve import curriculum_rows, starter, validate_report
from origami.evolve.curriculum import (
    CurriculumBatches,
    coordinates_for,
    aligned_loss,
    hidden_forward,
)

XY = {"N": [0, 1], "E": [1, 0], "NE": [1, 1], "W": [-1, 0]}
ROWS = [
    dict(prompt=f"Move {a} {i}", answer=a, pair=str(i), stage=stage, path=path)
    for i, stage in enumerate([2, 1, 2, 1])
    for a, path in (
        [("NE", ["E", "NE"]), ("N", ["W", "NE"])]
        if stage == 2
        else [("W", ["W"]), ("E", ["E"])]
    )
]


def test_authoring_and_schedule(tmp_path):
    from origami.evolve import save_lesson

    raw = starter()
    original = deepcopy(raw)
    task = RSI.curriculum(raw, rows=ROWS, coordinates=XY)
    assert raw == original
    lesson = task.lesson()
    assert lesson["settings"]["preserve_target"]
    save_lesson(lesson, tmp_path / "demo.json")
    assert RSI.from_json(tmp_path / "demo.json").lesson() == lesson
    changed = deepcopy(lesson)
    changed["lessons"][:2] = changed["lessons"][:2][::-1]
    with pytest.raises(ValueError, match="original order"):
        RSI(changed)
    with pytest.raises(ValueError, match="two pairs"):
        curriculum_rows(ROWS[:2], XY)
    items = lesson["lessons"]
    assert [x["prompt"] for x in items] == [x["prompt"] for x in ROWS]
    assert coordinates_for(items[0]["pair"]) == (2, (2, 1), (0, 1))
    rows = [(None, None, x["answer"], x["pair"]) for x in items]
    cfg = EvolveConfig(**dict(lesson["settings"], batch=4))
    plan = CurriculumBatches(
        [rows[i : i + 2] for i in range(0, len(rows), 2)], cfg, random.Random(3)
    )
    for cycle in range(3):
        parts = [plan.draw()[0] for i in range(2)]
        assert sorted(x[3] for b in parts for x in b) == sorted(x[3] for x in rows)
        if cycle == 0:
            assert [[coordinates_for(x[3])[0] for x in b] for b in parts] == [
                [1] * 4,
                [2] * 4,
            ]
    with pytest.raises(ValueError):
        task.run("unused", mode="search", out=tmp_path / "search")
    with pytest.raises(ValueError):
        task.run("unused", settings=dict(curriculum="off"), out=tmp_path / "off")


@pytest.mark.parametrize(
    "bad",
    [
        {"path": []},
        {"stage": -1},
        {"pair": "x"},
        {"answer": "invalid"},
        {"path": ["bad"]},
        {"path": ["W", "NE"]},
        {"path": ["N"] * 65},
    ],
)
def test_bad_paths(bad):
    rows = deepcopy(ROWS)
    rows[0].update(bad)
    with pytest.raises(ValueError):
        curriculum_rows(rows, XY)


def test_invalid_config_and_inconsistent_annotations():
    for kw in (
        dict(depth=1),
        dict(rehearsal="uniform"),
        dict(candidates=3),
        dict(format_objective="augment"),
        dict(geometry_weight=float("nan")),
        dict(counterfactual=1),
    ):
        with pytest.raises(ValueError):
            EvolveConfig(
                **dict(
                    dict(rehearsal="paired", curriculum="intrinsic", candidates=0), **kw
                )
            )
    for v in (dict(XY, N=[float("nan"), 1]), dict(XY, E=[1]), dict(XY, N=[0, 10001])):
        with pytest.raises(ValueError):
            curriculum_rows(ROWS, v)
    data = deepcopy(ROWS)
    del data[2]["path"]
    with pytest.raises(ValueError):
        curriculum_rows(data, XY)


def test_positive_control_and_wrong_geometry():
    torch = pytest.importorskip("torch")
    y = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])
    h = y.flip(1) * 2 + 7
    assert abs(aligned_loss(h, y, "hf").item()) < 1e-6
    assert aligned_loss(h, y[[0, 2, 1, 3]], "hf").item() > 0.1
    z = torch.randn(
        4, 6, generator=torch.Generator().manual_seed(12), requires_grad=True
    )
    for _ in range(80):
        loss = aligned_loss(z, y, "hf")
        g = torch.autograd.grad(loss, z)[0]
        with torch.no_grad():
            z -= 1.2 * g
    assert loss.item() < 0.001


def test_hidden_capture_uses_only_last_prompt_and_restores_on_failure():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    layer = torch.nn.Identity()
    net = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    model = SimpleNamespace(net=net, backend="hf")
    x = torch.arange(24.0).reshape(2, 4, 3).requires_grad_(True)
    model._forward = lambda rows: (layer(x), None)
    rows = [([1],), ([3, 2, 1],)]
    _, _, h = hidden_forward(model, rows)
    torch.testing.assert_close(h, torch.stack([x[0, 0], x[1, 2]]))
    h.sum().backward()
    assert x.grad.sum() == 6 and x.grad[:, 3].abs().sum() == 0

    def fail(rows):
        layer(x)
        raise RuntimeError("injected")

    model._forward = fail
    with pytest.raises(RuntimeError):
        hidden_forward(model, rows)
    assert not layer._forward_pre_hooks


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_real_model_and_receipt(tmp_path, backend):
    if backend == "mlx" and os.getenv("ORIGAMI_TEST_METAL") != "1":
        pytest.skip("Requires Metal")
    from test_rsi import tiny_case

    t, path, cfg = tiny_case(tmp_path)
    data = t.lesson()
    data["settings"].update(dict(cfg, depth=2, steps=3, rounds=1))
    rows = [dict(r, stage=1) for r in data["lessons"]]
    task = RSI.curriculum(data, rows=rows, coordinates={"A": [-1.0], "B": [1.0]})
    from origami import Evolve

    with Evolve(
        path,
        backend=backend,
        device="cpu" if backend == "hf" else "auto",
        config=EvolveConfig(**task.lesson()["settings"]),
    ) as e:
        prompts = ["red 0 A", "green 3 B"]
        current = e.relation_states(prompts)
        assert current.ndim == 2 and len(current) == 2
        np.testing.assert_allclose(
            current, e.relation_states(prompts, original=True), atol=1e-5
        )
    out = tmp_path / "run"
    result = task.run(
        path,
        out=out,
        backend=backend,
        device="cpu" if backend == "hf" else "auto",
        records=True,
    )
    r = result["report"]
    g = r["rounds"][0]["training"]["curriculum"]
    assert g["target"] == "answer" and g["loss"] + g["alignment"] == pytest.approx(1)
    assert task.verify_run(out)["integrity"] == "bound"
    for k in ("alignment", "distinct", "target"):
        bad = deepcopy(r)
        bad["rounds"][0]["training"]["curriculum"][k] = 999
        with pytest.raises(ValueError):
            validate_report(bad)


@pytest.mark.skipif(os.getenv("ORIGAMI_TEST_METAL") != "1", reason="Requires Metal")
def test_mlx_torch_gradient_parity():
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    y = np.array([[0, 1], [0, 2], [0, -1], [1, 0]], np.float32)
    h = np.random.default_rng(1).normal(size=(4, 7)).astype(np.float32)
    t = torch.tensor(h, requires_grad=True)
    loss = aligned_loss(t, torch.tensor(y), "hf")
    v, g = mx.value_and_grad(lambda x: aligned_loss(x, mx.array(y), "mlx"))(mx.array(h))
    np.testing.assert_allclose(v.item(), loss.item(), atol=2e-6)
    np.testing.assert_allclose(
        np.asarray(g), torch.autograd.grad(loss, t)[0].numpy(), atol=2e-6
    )


def test_probe_on_independent_compositions():
    from origami.evolve import predict_coordinates

    primitives = np.asarray([[1, 0], [0, 1], [0, -1], [-1, 0]])
    query = np.asarray([[1, 1], [-1, 1], [1, -1], [-1, -1]])
    rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    guess = predict_coordinates(primitives @ rotation, primitives, query @ rotation)
    np.testing.assert_array_equal(np.sign(guess), query)
    wrong = predict_coordinates(primitives @ rotation, -primitives, query @ rotation)
    np.testing.assert_allclose(guess, -wrong)
    with pytest.raises(ValueError):
        predict_coordinates(primitives, primitives, [[1, np.nan]])
    with pytest.raises(ValueError):
        predict_coordinates(primitives * 0, primitives, query)
    with pytest.raises(ValueError):
        predict_coordinates(primitives, primitives, query, ridge=0)


def test_hidden_objective_gradient_reaches_only_upstream_fold(tmp_path):
    torch = pytest.importorskip("torch")
    from test_generative import tiny, rows
    from origami import Evolve
    from origami.learning.generative import encode_rows
    from origami.evolve.curriculum import curriculum_forward

    config = EvolveConfig(
        depth=2,
        rank=2,
        tokens=6,
        batch=4,
        stop="eos",
        curriculum="intrinsic",
        rehearsal="paired",
        candidates=0,
    )
    path = tiny(tmp_path)
    data = curriculum_rows(
        [dict(x, stage=1) for x in rows(0)],
        {"answer red": [-1.0], "answer blue": [1.0]},
    )
    with Evolve(path, device="cpu", config=config) as model:
        batch = encode_rows(model.tok, data, set(), model.cfg, 256)
        direct = model._forward(batch)[0]
        result, _, loss, _ = curriculum_forward(model, batch)
        torch.testing.assert_close(result, direct)
        p = model.fold.params
        grads = torch.autograd.grad(loss, tuple(p.values()), allow_unused=True)
        active = {
            key.split(".")[0]
            for key, g in zip(p, grads)
            if g is not None and torch.any(g != 0)
        }
        assert active == {"0"}
        # The model sees response tokens at later positions. Changing them must
        # leave this pre-answer diagnostic unchanged.
        changed = deepcopy(batch)
        for r in changed:
            r[1][0] = 0
        torch.testing.assert_close(curriculum_forward(model, changed)[2], loss)
        config2 = EvolveConfig(
            depth=2, curriculum="output", rehearsal="paired", candidates=0
        )
        with pytest.raises(ValueError, match="distinct first tokens"):
            CurriculumBatches([batch[:2], batch[2:]], config2, random.Random(1))


@pytest.mark.skipif(os.getenv("ORIGAMI_TEST_METAL") != "1", reason="Requires Metal")
def test_native_steps_match_torch(tmp_path):
    pytest.importorskip("torch")
    from test_generative import tiny, rows
    from origami import Evolve
    from origami.learning.generative import encode_rows

    cfg = EvolveConfig(
        depth=2,
        rank=2,
        tokens=6,
        batch=4,
        stop="eos",
        curriculum="intrinsic",
        rehearsal="paired",
        candidates=0,
    )
    root = tiny(tmp_path, "Qwen3")
    data = curriculum_rows(
        [dict(x, stage=1) for x in rows(0)],
        {"answer red": [-1.0], "answer blue": [1.0]},
    )
    with (
        Evolve(root, config=cfg, device="cpu") as pt,
        Evolve(root, config=cfg, backend="mlx") as ml,
    ):
        ml.fold.restore({k: v.numpy() for k, v in pt.fold.snapshot().items()})
        a, b = [encode_rows(m.tok, data, set(), m.cfg, 256) for m in (pt, ml)]
        opts = [m._optimizer() for m in (pt, ml)]
        refs = [m._teacher([items[:2]])[0] for m, items in ((pt, a), (ml, b))]
        for _ in range(2):
            left = pt._step(a, a[:2], refs[0], None, 2, opts[0])
            right = ml._step(b, b[:2], refs[1], None, 2, opts[1])
            np.testing.assert_allclose(left, right, atol=2e-5)
        final = ml.fold.snapshot()
        for k, v in pt.fold.snapshot().items():
            np.testing.assert_allclose(v.numpy(), final[k], atol=5e-5)
