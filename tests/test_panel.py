"""Offline properties of the multi-task experiment. No model downloads or labels."""

import numpy as np
import pytest

from origami.benchmark import prepare_panel, train_panel
from origami.benchmark.convergence import stop, capture, work
from origami.benchmark.panel import TASKS, batches
from origami.benchmark.data import task_parts, questions
from origami.benchmark.readouts import fit_receiver, PanelReceiver, choose, CANDIDATES
from origami.benchmark.science import science_scores, anchor_weights
from origami.benchmark.transfer import transfer_one
from origami.benchmark.trial import cluster_ids, effects, select_rival
from origami.benchmark.engines import penalty


def test_panel_stopping_is_strict_and_consecutive():
    assert not stop([0.80, 0.87, 0.99])
    assert stop([0.80, 0.87, 0.99, 1.0])
    assert not stop([0.80, 0.87, 0.99, 0.77])
    assert stop([0.80, 0.87, 0.99, 0.77, 0.769, 0.766])
    assert not stop([0.80, 0.87, 0.99, 0.77, 0.769, 0.761])
    with pytest.raises(ArithmeticError):
        stop([0.5, float("nan")])


def test_cyclic_questions_follow_dataset_keys():
    assert task_parts("rte", {"premise": "A", "hypothesis": "B"})[-1] == ["Yes", "No"]
    assert task_parts("mrpc", {"sentence1": "A", "sentence2": "B"})[-1] == ["No", "Yes"]
    assert questions("sst2", {"sentence": "Hello"})[1].endswith(
        "A. Positive\nB. Negative\nAnswer:"
    )
    with pytest.raises(ValueError):
        questions("not_a_task", {})


def test_batch_limits_and_missing_inputs(tmp_path):
    xs = [[[1] * 13, [2] * 12], [[3], [4], [5]], [[8], [9]], [[11] * 17, [12] * 16]]
    groups = []
    for g, x, at in batches(xs, 64):
        assert (
            x.size <= 64 and x.shape[1] % 16 == 0 and len({len(xs[i]) for i in g}) == 1
        )
        groups += g
        assert x[np.arange(len(x)), at].tolist() == [r[-1] for i in g for r in xs[i]]
    assert sorted(groups) == list(range(len(xs)))
    with pytest.raises(ValueError):
        list(batches(xs, 16))
    with pytest.raises(FileNotFoundError):
        prepare_panel(tmp_path)
    with pytest.raises(ValueError):
        prepare_panel(tmp_path, download="yes")
    with pytest.raises(ValueError):
        train_panel(tmp_path, tmp_path / "result", backend="mlx", epochs=1)
    with pytest.raises(ValueError):
        train_panel(tmp_path, tmp_path / "result", backend="cpu")
    assert not (tmp_path / "result").exists()


def test_simple_and_expanded_menus_apply_equal_gate():
    c = dict.fromkeys(CANDIDATES, 5)
    c["first"] = 6
    assert choose(c, CANDIDATES) == "mean"
    c["mix"] = 7
    assert choose(c, CANDIDATES) == "mix"
    table = {
        a: {"t": {"policy": "mix", "simple": "mean", "dev": c}}
        for a in ("ce", "consistency")
    }
    assert select_rival(table, "t") == ["ce", "mix"]
    assert select_rival(table, "t", simple=True) == ["ce", "mean"]


def test_clustered_paired_resampling():
    pair = [
        {"sentence1": a, "sentence2": b}
        for a, b in [("a", " B"), ("C", "D"), ("c", "b"), ("x", "y")]
    ]
    groups = cluster_ids("mrpc", pair)
    assert groups[0] == groups[1] == groups[2] != groups[3]
    effect, boot = effects(np.array([0, 0, 0, 1]), [0] * 4, [1] * 4, groups, 41)
    assert effect["fixes"] == 3 and effect["harms"] == 1 and effect["clusters"] == 2
    assert set(boot) == {-1.0, 0.5, 1.0}
    with pytest.raises(ValueError):
        effects([1], [], [1], [1], 0)


def simulated(n=36, k=3, d=9):
    y = np.arange(n) % k
    h = np.eye(k, d)[(y[:, None] - np.arange(k)) % k]
    h[:, :, -1] = 100
    return h, y, np.eye(k, d)


def test_receiver_shift_invariance_and_roundtrip(tmp_path):
    h, y, head = simulated()
    rx, info = fit_receiver(h[:24], y[:24], h[24:], y[24:], head, 40)
    assert info["policy"] == "mean" and info["dev"]["contrast"] == 12
    scores = rx.scores(h)
    rng = np.random.default_rng(40)
    altered = h + rng.normal(size=(len(h), 1, h.shape[2]))
    np.testing.assert_allclose(
        rx.scores(altered)["contrast"], scores["contrast"], atol=1.0e-9
    )
    assert not np.allclose(rx.scores(altered)["first"], scores["first"])
    rx.save(tmp_path / "a")
    restored = PanelReceiver.load(tmp_path / "a")
    np.testing.assert_array_equal(scores["mix"], restored.scores(h)["mix"])
    with pytest.raises(ValueError):
        rx.scores(h[:, :, :-1])
    with pytest.raises(ValueError):
        fit_receiver(h, y + 3, h, y, head, 40)
    with pytest.raises(FileExistsError):
        rx.save(tmp_path / "a")


def test_bounded_inverse_and_equal_length_reverse():
    h, y, w = simulated()
    rx, _ = fit_receiver(h, y, h, y, w, 22)
    request = np.roll(h[:, 0, :3], 1, axis=1)
    arms, stats = rx.interventions(h, request, 40)
    assert stats["direct_agreement"] == len(y) and stats["clipped"] == 0
    base = h[:, 0] @ w.T
    np.testing.assert_allclose(arms["inverse"] + arms["reverse"], 2 * base)
    np.testing.assert_allclose(
        np.linalg.norm(arms["shuffled"] - base, axis=1),
        np.linalg.norm(arms["inverse"] - base, axis=1),
    )
    assert rx.interventions(h, request * 500, 40)[1]["clipped"] == len(h)


def test_transfer_requires_fixed_receiver_and_correct_pairing():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(80, 2, 6))
    z = x @ rng.normal(size=(6, 10))
    test = rng.normal(size=(24, 2, 6))
    votes, info, packed = transfer_one(x, z, 48, np.eye(2, 6), np.eye(2, 10), test, 40)
    assert info["accepted"] and not info["mispaired_accepted"]
    assert packed[0].shape == (6, 2)
    np.testing.assert_array_equal(votes["native"], votes["mispaired"])
    with pytest.raises(ValueError):
        transfer_one(x, z[:-1], 48, np.eye(2, 6), np.eye(2, 10), test, 40)


def test_slot_transfer_to_unseen_arity():
    anchors = {}
    labels = {}
    for task in TASKS:
        h, y, _ = simulated(n=60, k=3 if task == "cb" else 2)
        anchors["fit_" + task] = h
        labels[task] = y
    coef = anchor_weights(anchors, labels, 40)
    for k in (3, 4, 5):
        h, y, w = simulated(n=60, k=k)
        votes = science_scores(h, w, coef)
        np.testing.assert_array_equal(votes["transferred"].argmax(1), y)
        shifted = science_scores(np.roll(h, 1, axis=1), w, coef)
        for method in ("transferred", "mean", "blend"):
            np.testing.assert_allclose(
                shifted[method], np.roll(votes[method], 1, axis=1), atol=1e-10
            )


def test_joint_penalty_isolates_extra_objective():
    rng = np.random.default_rng(20)
    y = np.array([0, 1, 1, 0])
    w = np.eye(2, 6)
    h = rng.normal(size=(4, 6))
    z = h @ w.T
    val = lambda arm: penalty(np, h, w, y, z, arm, 2.0)
    assert val("joint") == pytest.approx(val("origami") + val("consistency") - 2.0)
    assert val("joint") > val("consistency") > val("ce")


def test_aggregate_export_cannot_embed_script(tmp_path):
    from origami.benchmark import dashboard

    artifact = tmp_path / "report.html"
    bad = "</script><script>alert(8)</script>"
    dashboard({"test": bad}, artifact)
    page = artifact.read_text(encoding="utf-8")
    assert bad not in page and "PANEL_DATA" not in page and "<script src" not in page
    assert "default-src 'none'" in page
    with pytest.raises(FileExistsError):
        dashboard({}, artifact)


def test_head_switches_and_capture_restore_order():
    from types import SimpleNamespace

    class SmallNet:
        device = "cpu"
        t = SimpleNamespace(long=None, as_tensor=lambda a, **kwargs: a)
        ids = np.arange(2)

        def read(self, x, at):
            return np.repeat(x[np.arange(len(x)), at, None], 4, axis=1)

        def weights(self):
            return np.eye(len(self.ids), 4)

    panels = {}
    for i, t in enumerate(TASKS):
        k = 3 if t == "cb" else 2
        items = [[[4] * (5 - i) + [i + 1, r + 1] for r in range(k)]]
        panels[t] = (items, np.arange(k), np.array([0]))
    ledger = work()
    measured = capture(SmallNet(), panels, ledger, 64)
    for t, (states, head) in measured.items():
        np.testing.assert_array_equal(states[0, :, 0], np.arange(1, len(head) + 1))
        assert len(head) == (3 if t == "cb" else 2)
    assert ledger["views"] == 11 and ledger["padded"] >= ledger["tokens"]


def test_multitask_notebook_is_clean():
    import json
    from pathlib import Path

    f = Path(__file__).resolve().parents[1] / "examples/benchmark/Multitask.ipynb"
    b = json.loads(f.read_text(encoding="utf-8"))
    for cell in b["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and not cell["outputs"]
            compile("".join(cell["source"]), str(f), "exec")


def test_motion_fraction_is_receiver_specific_and_orthogonal_invariant():
    from origami.benchmark.diagnostics import observable_motion

    h = np.array([[[1.0, 2, 0], [-1, -2, 0]], [[1, 2, 3], [1, 2, 3]]])
    w = np.array([[1.0, 0, 9], [-1, 0, 9]])
    p = observable_motion(h, w)
    assert p["rank"] == 1 and p["stable"] == 1 and p["zero_motion"] == 1
    assert p["visible_fraction"] == pytest.approx(0.1)
    r = np.linalg.qr(np.random.default_rng(24).normal(size=(3, 3)))[0]
    q = observable_motion(h @ r, w @ r)
    assert p == pytest.approx(q)
    assert observable_motion(h, w[:, [1, 0, 2]])["visible_fraction"] == pytest.approx(
        0.4
    )
    assert observable_motion(h, np.zeros_like(w))["visible_fraction"] == 0
    with pytest.raises(ValueError):
        observable_motion(h, w[:1])


def test_single_request_inspection_preserves_scores_and_charges_clipping():
    from origami.benchmark.deploy import inspect_states

    w = np.eye(2, 3)
    x = np.array([[1.0, 0, 100], [0, 1, 100]])
    a = inspect_states(x, w, np.array([3, 4]), ["A", "B"])
    assert a["order_answers"] == ["A", "A"]
    assert a["projected_answer"] == "B" and a["max_score_error"] < 1e-10
    assert not a["clipped"]
    b = inspect_states(x, w, np.array([0, 1000]), ["A", "B"])
    assert b["clipped"] and b["relative_norm"] == pytest.approx(0.05)


def test_public_panel_numbers_follow_counts_and_registered_endpoint():
    from pathlib import Path
    import json

    s = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/panel-40.json").read_text()
    )
    b = s["benchmark"]
    sizes = {"sst2": 872, "mrpc": 408, "rte": 277, "cb": 56, "copa": 100}
    assert s["primary"] == ["sst2", "mrpc", "rte"]
    assert s["science"]["counts"] == {"ARC-Easy": 570, "ARC-Challenge": 299}
    assert s["parameters"] == 361821120
    sums = []
    for name, z in s["training"].items():
        losses = [q["dev"] for q in z["history"]]
        assert z["converged"] and stop(losses) and not stop(losses[:-1])
        assert z["selected_epoch"] == 1 + losses.index(min(losses))
        assert z["reloaded"] == pytest.approx(min(losses), abs=0.0001)
    for t, n in sizes.items():
        row = b["scores"][t]
        assert sum(int(v) for v in (s["split"][t]["fit"], s["split"][t]["dev"])) > 0
        for arm, methods in row.items():
            d = s["motion"]["readout"][arm][t]
            assert d["items"] == n and d["rank"] == (2 if t == "cb" else 1)
            assert 0 <= d["visible_fraction"] <= 1 and 0 <= d["stable"] <= n
            assert b["costs"][arm]["views"] == 3482
            for m, v in methods.items():
                assert v["total"] == n and v["accuracy"] == pytest.approx(
                    v["correct"] / n
                )
            assert methods["selected"] == methods[s["development"][arm][t]["policy"]]
        a, m = s["conventional"][t]
        diff = row["joint"]["selected"]["correct"] - row[a][m]["correct"]
        z = b["paired"][t]["conventional"]
        assert diff == z["fixes"] - z["harms"]
        sums.append(diff / n)
        assert s["steering"]["tasks"][t]["restores"] == 24
        for q in s["transfer"]["methods"].values():
            if not q[t]["accepted"]:
                assert q[t]["scores"]["bridge"] == q[t]["scores"]["native"]
    f = b["primary"]["conventional"]
    assert f["delta"] == pytest.approx(sum(sums[:3]) / 3)
    assert s["mean_accuracy"]["joint"] - s["mean_accuracy"][
        "conventional"
    ] == pytest.approx(f["delta"])
    assert b["passed"] == (
        f["delta"] >= 0.03 and f["interval"][0] > 0 and min(sums) >= -0.03
    )


def test_standalone_frozen_rejects_bad_inputs(tmp_path):
    from origami.benchmark import compile_frozen

    with pytest.raises(FileExistsError):
        compile_frozen(tmp_path, tmp_path, backend="mlx")
    with pytest.raises(ValueError):
        compile_frozen(tmp_path, tmp_path / "new", backend="torch", size="unknown")
    with pytest.raises(FileNotFoundError):
        compile_frozen(tmp_path, tmp_path / "new", backend="torch", size="135M")
    assert not (tmp_path / "new").exists()


def test_position_scores_undo_rotations_for_every_letter():
    from origami.benchmark.positions import by_position
    from origami.benchmark.train import aligned

    rng = np.random.default_rng(31)
    for k in range(2, 6):
        z = rng.normal(size=(23, k, k))
        actual = by_position(z)
        v = aligned(z)
        np.testing.assert_allclose(
            actual.mean(2), (v - v.mean(2, keepdims=True)).mean(1), atol=1e-12
        )
        for j in range(k):
            np.testing.assert_allclose(
                actual[:, :, j], np.roll(z[:, :, j] - z.mean(-1), j, axis=1)
            )
    with pytest.raises(ValueError):
        by_position(z[:, :, :2])


def test_extra_replay_matches_primary_and_standalone_matches_readouts():
    import json
    from pathlib import Path

    data = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/panel-40.json").read_text()
    )
    assert data["positions"]["lock"] == data["benchmark"]["decisions"]
    for source, arm in [("360M", "frozen"), ("135M", "small")]:
        assert data["standalone"][source]["scores"] == data["development"][arm]
        for t in TASKS:
            d = data["secondary"][arm][t]
            assert (
                sum(d["histograms"]["bridge"])
                == data["transfer"]["methods"][arm][t]["n"]
            )
    for t, panel in data["positions"]["scores"].items():
        for a in ("ce", "joint"):
            for m, k in (("mean", "mean"), ("A", "native_A")):
                assert panel[m][a]["original"] == data["science"]["scores"][t][a][k]
                x = panel[m][a]
                assert x["both_correct"] <= min(
                    x["original"], x["reversed"], panel[m]["n"] - x["changed"]
                )
