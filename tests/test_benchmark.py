"""No weights, network or accelerator required for the benchmark invariants."""

import json
from pathlib import Path
import numpy as np
import pytest
from origami.benchmark.data import batches, prepare, questions
from origami.benchmark.evaluate import metrics, paired
from origami.benchmark.receiver import center, compile_receiver, inverse, OrderReceiver
from origami.benchmark.train import aligned, targets, train
from origami.benchmark.engines import penalty


def test_cyclic_targets_and_alignment():
    templates = questions("cb", dict(premise="A", hypothesis="B"))
    assert [s.split("A. ")[1].splitlines()[0] for s in templates] == [
        "Yes",
        "No",
        "Unclear",
    ]
    assert questions(
        "copa", dict(premise="P", question="effect", choice1="x", choice2="y")
    )[1].endswith("A. y\nB. x\nAnswer:")
    truth = np.array([1, 0, 2])
    rotated = targets(truth, [0, 1, 2], 3)
    assert rotated.tolist() == [1, 0, 2, 0, 2, 1, 2, 1, 0]
    logits = np.eye(3)[rotated].reshape(3, 3, 3)
    np.testing.assert_array_equal(
        aligned(logits).argmax(-1), np.repeat(truth[:, None], 3, axis=1)
    )


def test_masked_position_precedes_right_padding():
    rows = [[[31, 45], [52]], [[23], [99]]]
    group, x, at = next(batches(rows, 2))
    assert group == [1, 0]
    assert x.shape == (4, 16)
    assert x[np.arange(4), at].tolist() == [23, 99, 45, 52]
    assert not x[:, 2:].any()


def test_inverse_recovers_contrasts_and_preserves_null_space():
    w = np.eye(3, 5)
    x = np.array([[0.2, 0.4, 0.6, 6.0, 8.0]])
    q = np.array([[0.25, 0.35, 0.6]])
    edited, s = inverse(x, w, q)
    np.testing.assert_allclose(center(edited @ w.T), center(q), atol=1.0e-11)
    np.testing.assert_array_equal(edited[:, 3:], x[:, 3:])
    np.testing.assert_allclose((edited - x).sum(), 0, atol=1.0e-11)
    assert s[0] == 1
    far, s = inverse(x, w, q * 100.0)
    assert 0 < s[0] < 1
    np.testing.assert_allclose(np.linalg.norm(far - x), 0.05 * np.linalg.norm(x))
    with pytest.raises(ValueError):
        inverse(x, np.ones_like(w), q)


def test_loss_distinguishes_receiver_alignment_from_just_repetition():
    y = np.array([1, 0, 2])
    w = np.eye(3)
    h = w[y]
    assert penalty(np, h, w, y, h, "origami", 0.0) < 1e-6
    assert penalty(np, -h, w, y, -h, "origami", 0.0) > 0.49
    assert penalty(np, h, w, y, h, "consistency", 0.0) < 1e-12
    assert penalty(np, -h, w, y, -h, "consistency", 0.0) < 1e-12


def synthetic():
    # A task-irrelevant offset and an exactly recoverable order-dependent signal.
    y = np.arange(24) % 3
    h = np.eye(3)[(y[:, None] - np.arange(3)) % 3]
    return np.concatenate([h, np.full((24, 3, 1), 80.0)], axis=-1), y, np.eye(3, 4)


def test_independent_receiver_roundtrip_and_tie_rule(tmp_path):
    h, y, w = synthetic()
    rx, info = compile_receiver(h[:18], y[:18], h[18:], y[18:], w, 1)
    assert rx.policy == "mean" and info["inverse_harms"] == 0
    rx.save(tmp_path / "receiver.npz")
    read = OrderReceiver.load(tmp_path / "receiver.npz")
    votes, _ = read.score(h)
    np.testing.assert_array_equal(votes["inverse"].argmax(1), y)
    np.testing.assert_allclose(
        center(votes["inverse"]), center(votes["ridge"]), atol=1e-8
    )
    shifted = h + np.arange(len(h))[:, None, None]
    np.testing.assert_allclose(votes["ridge"], read.score(shifted)[0]["ridge"])
    assert not np.allclose(votes["shuffled"], votes["inverse"])
    with pytest.raises(ValueError):
        read.score(h * np.nan)
    with pytest.raises(ValueError):
        compile_receiver(h, y - 1, h, y, w, 1)


def test_receiver_veto_survives_better_average_accuracy():
    h, y, w = synthetic()
    # Poison one dev item's centered contrasts, then bias first choices
    # on the other rows without affecting the ridge receiver.
    dev = h[18:].copy()
    dev[0] = h[1]
    dev[0, :, 0] += 2
    dev[1:, :, 0] += 2
    rx, info = compile_receiver(h[:18], y[:18], dev, y[18:], w, 1)
    assert info["inverse_harms"] == 1
    assert info["dev"]["inverse"] > info["dev"]["first"]
    assert rx.policy != "inverse"


def test_paired_work_and_harm():
    y = np.array([0, 0, 1, 1])
    v = np.array([0, 1, 0, 1])
    assert metrics(y, v, 2) == dict(correct=2, total=4, accuracy=0.5, macro_f1=0.5)
    diff = paired(y, v, 1 - v)
    assert diff["fixes"] == diff["harms"] == 2 and diff["gain"] == 0
    assert paired(y, v, v)["interval"] == [0.0, 0.0]


def test_fail_closed_config_and_corrupt_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/cb-train.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="pinned"):
        prepare(tmp_path)
    for arg in (
        {"epochs": 0},
        {"lr": float("nan")},
        {"smoke": "false"},
        {"batch": True},
    ):
        with pytest.raises(ValueError):
            train(tmp_path, tmp_path / "out", task="cb", backend="torch", **arg)
    assert not (tmp_path / "out").exists()


def test_notebooks_do_not_ship_private_outputs():
    for book in ("benchmark/Train_and_evaluate", "portable/First_steps"):
        file = Path(__file__).resolve().parents[1] / "examples" / (book + ".ipynb")
        cells = json.loads(file.read_text(encoding="utf-8"))["cells"]
        for c in cells:
            if c["cell_type"] == "code":
                assert not c["outputs"] and c["execution_count"] is None
                compile("".join(c["source"]), str(file), "exec")
