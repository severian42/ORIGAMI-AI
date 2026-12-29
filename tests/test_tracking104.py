"""Tracking observes candidate states. It cannot authorize a new skill."""

from copy import deepcopy

import pytest

from origami.unified import CapabilityTracking as Config
from origami.unified import tracking, shared
from origami.unified.windows import verify_windows


def examples():
    return {
        k: [
            dict(prompt=f"{k} {i}", answer="left" if i % 2 else "right")
            for i in range(4)
        ]
        for k in ("old", "new")
    }


def sample(a, b, loss=0.3):
    return dict(
        values={
            k: [[float(g), loss] for g in values]
            for k, values in zip(("old", "new"), (a, b))
        },
        fit_positions=128,
        vocab_rows=16,
    )


def test_swap_and_grouping():
    base = sample([1, 1, 1, -1], [-1] * 4)
    # Matched number of correct answers, both losses, and the same old margins.
    keep = sample([1, 1, 1, -1], [1] * 4)
    swap = sample([1, 1, -1, 1], [1] * 4)
    a, b = [tracking.assess(base, x, {"old"}, 0.2) for x in (keep, swap)]
    for name in ("accuracy", "validation_loss", "training_loss"):
        assert tracking.priority(name, a) == tracking.priority(name, b)
    assert a["old_lost"] == 0 and b["old_lost"] == 1
    assert tracking.priority("relational", a) > tracking.priority("relational", b)
    x = sample([1] * 4, [1] * 4 + [-1] * 4)
    y = sample([1] * 4, [1, 1, -1, -1] * 2)
    a, b = [tracking.assess(y, t, {"old"}, 0.2) for t in (x, y)]
    assert a["hits"] == b["hits"]
    assert a["weakest_new"] == 0.5 and b["weakest_new"] == 0
    assert tracking.priority("relational", a) > tracking.priority("relational", b)
    for bad in (-1, 0.0, False, 65537):
        with pytest.raises(ValueError):
            Config(max_examples=bad)
    with pytest.raises(ValueError):
        Config("other")
    x["values"]["new"][0][0] = float("inf")
    with pytest.raises(ValueError, match="values"):
        tracking.assess(y, x, {"old"}, 0.2)


def test_alignment_and_budget():
    panel = examples()
    checks = dict.fromkeys(panel, shared._exact)
    tracking.validate(panel, checks, Config(max_examples=24), 2, 2)
    with pytest.raises(ValueError, match="budget"):
        tracking.validate(panel, checks, Config(max_examples=23), 2, 2)
    panel["old"][2:] = panel["old"][2:][::-1]
    with pytest.raises(ValueError, match="Align"):
        tracking.validate(panel, checks, Config(), 2, 2)
    panel["old"] = panel["old"][:2]
    with pytest.raises(ValueError, match="four"):
        tracking.validate(panel, checks, Config(), 2, 2)


def test_capture_before_update_and_replay(monkeypatch):
    from test_windows103 import Fold
    from types import SimpleNamespace

    fold = Fold()
    net = SimpleNamespace(fold=fold, _optimizer=lambda: None)

    def read(net, bank, check):
        i = fold.step
        return sample(
            [1, 1, 1, -1] if i < 3 else [1, 1, -1, 1],
            [1] * 4 if i >= 2 else [-1] * 4,
            1 / (i + 1),
        )

    def advance(net, rows, policy, opt, lr):
        fold.step += 1
        return dict(
            contrast=[2.0] * 2, bias=[0.0] * 2, worst=[1.0] * 4, ce=[1 / fold.step] * 4
        )

    def ask(net, panel, check):
        return {k: [r["answer"] for r in rows] for k, rows in panel.items()}

    monkeypatch.setattr(shared, "measure", read)
    monkeypatch.setattr(tracking, "measure", read)
    monkeypatch.setattr(shared, "update", advance)
    monkeypatch.setattr(shared, "_ask", ask)
    panel = examples()
    checks = dict.fromkeys(panel, shared._exact)
    traces = []
    for selector in ("relational", "validation_loss", "training_loss", "accuracy"):
        fold.step = 0
        trace, *_ = shared._fit(
            net,
            dict.fromkeys(panel, [0] * 8),
            panel,
            checks,
            "inherit",
            None,
            lambda: None,
            windows=Config(selector),
            old={"old"},
            witnesses={},
            policy="relational",
            epochs=2,
            lr=0.001,
            norm_cap=0.3,
            seed=99,
        )
        traces.append([e["window"]["endpoint"] for e in trace["rounds"]])
        r = dict(
            trace=trace,
            windows=vars(Config(selector)),
            previous_skills=["old"],
            skills=sorted(panel),
            lineage=["p"],
            policy="relational",
            initialization="inherit",
            transfer={},
            norm_cap=0.3,
            work=dict(fit_positions=1500, vocab_rows=200),
        )
        verify_windows(r, trace, panel, checks)
        result = shared.SharedResult(r, None, None)
        assert (
            result.selected_step == fold.step == (2 if selector == "relational" else 7)
        )
        assert len(result.capability_history()) == 6
        assert (
            not result.passed
            and sum(row["selected"] for row in result.capability_history()) == 1
        )
        for tamper in ("nomination", "value", "reference", "work", "missing"):
            clone = deepcopy(r)
            w = clone["trace"]["rounds"][0]["window"]
            if tamper == "nomination":
                w["local"] = 1
            if tamper == "value":
                w["samples"][1]["values"]["old"][0][1] = -1
            if tamper == "reference":
                w["reference"] = sample([1] * 4, [1] * 4)
            if tamper == "work":
                w["samples"][0]["fit_positions"] = 129
            if tamper == "missing":
                w["samples"].pop()
            with pytest.raises(ValueError, match="tracking"):
                verify_windows(clone, clone["trace"], panel, checks)
    assert all(x == traces[0] for x in traces)


def test_hf_probe(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_generative import tiny
    from origami.evolve.job import DEFAULTS, _open

    with _open(
        str(tiny(tmp_path)), "hf", dict(DEFAULTS, rank=2, depth=2, tokens=4, stop="eos")
    ) as net:
        panel = examples()
        for i, rows in enumerate(panel.values()):
            for j, row in enumerate(rows):
                row.update(
                    prompt=f"answer {10*i+j}",
                    answer="answer " + ("red" if j % 2 else "blue"),
                )
        bank = shared._panel(net, panel, set())
        before = net.fold.identifier()
        probe = tracking.measure(net, bank, lambda: None)
        assert net.fold.identifier() == before
        for k, rows in bank.items():
            for (gap, loss), row in zip(probe["values"][k], rows, strict=True):
                with torch.no_grad():
                    z, y = net._forward([row])
                    raw = z.log_softmax(-1)
                    target = raw.gather(-1, y.unsqueeze(-1)).squeeze(-1)
                    assert loss == pytest.approx(float(-target.mean()), abs=1e-5)
                    assert (gap > 0) == bool((z.argmax(-1) == y).all())


def test_replay_costs_and_private_review():
    from origami.unified.review import _review_tracking

    fixture = sample([1, 1, 1, 1], [1, 1, 1, 1])
    w = dict(
        step=1, local=1, samples=[fixture], reference=fixture, readings=[{"loss": 0.2}]
    )
    e = dict(window=w, epoch=1, steps=[{}, {}], dev={"old": dict(after=4, n=4, lost=0)})
    report = dict(
        windows=vars(Config()),
        trace=dict(rounds=[e], selected=1),
        previous_skills=["old"],
        after={"new": ["PRIVATE"]},
    )
    result = shared.SharedResult(report, None, None)
    assert result.capability_work() == dict(
        observations=2, examples=16, fit_positions=256, vocab_rows=32
    )
    text = "".join(_review_tracking(report))
    assert "PRIVATE" not in text and "<script" not in text
    assert "step 1" in text and "16 example reads" in text
    report["trace"]["rounds"] = []
    with pytest.raises(ValueError, match="changed"):
        result.capability_work()
    with pytest.raises(ValueError, match="changed"):
        result.capability_history()
    assert not tracking.trajectory(report)
    assert tracking.probe_work(report)["examples"] == 0
    assert "skipped" in "".join(_review_tracking(report))


def test_full_transformer_tracking_resume(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_generative import tiny
    from origami.evolve.job import DEFAULTS, _open

    with _open(
        str(tiny(tmp_path)), "hf", dict(DEFAULTS, rank=2, depth=2, tokens=4, stop="eos")
    ) as net:
        net._runtime_single = True

        def panel(start):
            return {
                k: [
                    dict(
                        prompt=f"answer {start+i+j}",
                        answer="answer " + ("red" if j % 2 else "blue"),
                    )
                    for j in range(8)
                ]
                for k, i in (("old", 0), ("new", 8))
            }

        seen = set()
        bank = shared._panel(net, panel(0), seen)
        dev = panel(16)
        fixed = shared._panel(net, dev, seen)
        original = net.fold.snapshot()

        def trial(cfg):
            net.fold.restore(original)
            trace, *_ = shared._fit(
                net,
                bank,
                dev,
                dict.fromkeys(bank, shared._exact),
                "inherit",
                None,
                lambda: None,
                windows=cfg,
                witnesses=fixed,
                old={"old"},
                policy="relational",
                epochs=2,
                seed=68,
                lr=0.003,
                norm_cap=0.4,
            )
            assert (
                net.fold.identifier()
                == trace["rounds"][trace["selected"] - 1]["identifier"]
            )
            return trace["rounds"]

        baseline = trial(None)
        for selector in ("relational", "training_loss", "validation_loss"):
            actual = trial(Config(selector))
            for base, tracked in zip(baseline, actual, strict=True):
                assert base["steps"] == tracked["steps"]
                assert base["identifier"] == tracked["window"]["endpoint"]


def test_calibration_separates_format_false_alarms_from_missed_losses():
    panel = examples()
    before = {k: [r["answer"] for r in v] for k, v in panel.items()}
    after = deepcopy(before)
    after["old"][0] = "left"
    after["old"][1] = " left "
    ref = sample([0, 2, 2, 2], [1] * 4)
    current = sample([-1, -2, 1, 1], [1] * 4)
    w = dict(local=1, step=2, reference=ref, samples=[current])
    epoch = dict(identifier="repeated", outputs=after, window=w)
    record = dict(
        windows=vars(Config()),
        previous_skills=["old"],
        trace=dict(start=before, rounds=[epoch, epoch]),
    )
    result = tracking.calibration(record, panel, {})
    assert len(result) == 1 and "left" not in str(result)
    stats = result[0]["skills"]["old"]
    assert stats["reference_ties"] == stats["old_lost"] == stats["missed_losses"] == 1
    assert stats["false_alerts"] == stats["alternate_correct"] == 1
    with pytest.raises(ValueError, match="No capability"):
        tracking.calibration({}, panel, {})
