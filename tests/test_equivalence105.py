"""Test receiver access, counterfactual labels, tampering and noninterference."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from origami.unified import ReceiverVerification as Config, receiver_change
from origami.unified import shared, tracking, equivalence as eq
from origami.unified.windows import verify_windows
from origami.unified.review import _review_tracking
from origami.unified.visual import shape
from test_tracking104 import examples, sample
from test_windows103 import Fold


def test_same_answer_different_receiver():
    x = '<rect width="7" height="11"/>'
    y = "<rect height='11' width='7' />"

    def geometry(a, b):
        try:
            return shape(a) == shape(b)
        except ValueError:
            return False

    assert receiver_change(x, x, y, geometry) == "equivalent"
    assert receiver_change(x, x, y, shared._exact) == "forgotten"
    assert receiver_change(x, y, y, geometry) == "retained"
    assert receiver_change(x, x, None, geometry) == "forgotten"
    assert receiver_change(x, y, x.replace("7", "6"), geometry) == "forgotten"
    assert receiver_change(x, x, y + y, geometry) == "forgotten"
    assert receiver_change(x, None, y, geometry) == "gained"
    assert receiver_change(x, "?", "?", geometry) == "unresolved"
    with pytest.raises(ValueError, match="bool"):
        receiver_change(x, x, y, lambda *_: 1)
    with pytest.raises(ValueError, match="text"):
        receiver_change(x, x, 2, geometry)


@pytest.mark.parametrize(
    "args",
    [
        dict(max_generations=0),
        dict(max_generations=True),
        dict(checks_per_step=0),
        dict(checks_per_step=-1),
        dict(checks_per_step=1.0),
        dict(max_generations=65537),
        dict(checks_per_step=6, max_generations=5),
        dict(max_examples=False),
        dict(selector="relational"),
    ],
)
def test_invalid(args):
    with pytest.raises(ValueError):
        Config(**args)


def test_budget_and_selection():
    panel = examples()
    Config(checks_per_step=3, max_generations=18).validate_budget(panel, 4, 2)
    for config in [
        Config(checks_per_step=3, max_generations=17),
        Config(checks_per_step=9),
    ]:
        with pytest.raises(ValueError, match="budget"):
            config.validate_budget(panel, 4, 2)
    adapted = sample([-3, 0, 0.1, -2], [0] * 4)
    base = dict(accepted={"old": [True, True, True, False]})
    assert eq.select(base, adapted, {"old"}, 3) == [("old", 1), ("old", 0), ("old", 2)]
    with pytest.raises(ValueError, match="distinguish"):
        shared._validate_pairs(panel, dict.fromkeys(panel, lambda *_: True))


def fixture(monkeypatch, selector):
    """One tied parent, a different serialization, then a silent reversal."""
    fold = Fold()
    panel = examples()

    def generate(prompts, original=False):
        output = []
        for p in prompts:
            k, j = p.split()
            net.work["decode_positions"] += 5
            answer = panel[k][int(j)]["answer"]
            if p == "old 0" and fold.step > 0:
                answer = " left" if fold.step > 1 else " right"
            output.append(answer)
        return output

    net = SimpleNamespace(
        fold=fold,
        generate=generate,
        work=dict(decode_positions=0),
        _optimizer=lambda: None,
    )

    def read(net, bank, check):
        return sample(
            [0 if not fold.step else -1, 1, 1, 1], [1] * 4, 1 / (fold.step + 1)
        )

    def update(net, rows, policy, opt, lr):
        fold.step += 1
        return dict(
            contrast=[2.0] * 2, bias=[0.0] * 2, worst=[1.0] * 4, ce=[1 / fold.step] * 4
        )

    monkeypatch.setattr(shared, "measure", read)
    monkeypatch.setattr(tracking, "measure", read)
    monkeypatch.setattr(shared, "update", update)
    checks = dict.fromkeys(panel, shared._exact)
    cfg = Config(selector, checks_per_step=1, max_generations=3)
    trace, *_ = shared._fit(
        net,
        dict.fromkeys(panel, [0] * 8),
        panel,
        checks,
        "inherit",
        None,
        lambda: None,
        windows=cfg,
        old={"old"},
        witnesses={},
        policy="relational",
        epochs=1,
        lr=0.001,
        norm_cap=0.3,
        seed=21,
    )
    r = dict(
        trace=trace,
        windows=vars(cfg),
        previous_skills=["old"],
        skills=sorted(panel),
        lineage=["p"],
        policy="relational",
        initialization="inherit",
        transfer={},
        norm_cap=0.3,
        work=dict(fit_positions=1024, vocab_rows=96, **net.work),
    )
    verify_windows(r, trace, panel, checks)
    return r, panel, checks


def test_identical_access_different_decisions(monkeypatch):
    logs = []
    for rule in ("receiver", "validation_loss", "training_loss"):
        report, dev, checks = fixture(monkeypatch, rule)
        logs.append(report["trace"]["rounds"][0]["window"]["samples"])
        result = shared.SharedResult(report, None, None)
        assert result.selected_step == (1 if rule == "receiver" else 3)
        hist = result.equivalence_history()
        assert [r["old_lost"] for r in hist] == [0, 1, 1]
        assert hist[0]["equivalent"] == hist[0]["cleared_alerts"] == 1
        assert sum(r["decode_positions"] for r in hist) == 15
        assert result.capability_history()[0]["old_tracked"] == 4
        page = "".join(_review_tracking(report))
        assert (
            "Receiver checks" in page and " right" not in page and "old 0" not in page
        )
        report["trace"]["start"]["old"][0] = "left"
        with pytest.raises(ValueError, match="changed"):
            result.equivalence_history()
    assert logs[0] == logs[1] == logs[2]


@pytest.mark.parametrize(
    "bad",
    ["id", "change", "count", "baseline", "weight", "answer", "work", "off", "budget"],
)
def test_replayed_receipt(monkeypatch, bad):
    r, panel, checks = fixture(monkeypatch, "receiver")
    w = r["trace"]["rounds"][0]["window"]
    s = w["samples"][0]
    q = s["queries"][0]
    if bad == "id":
        q["index"] = 1
    if bad == "change":
        q["change"] = "retained"
    if bad == "count":
        s["queries"].append(deepcopy(q))
    if bad == "baseline":
        w["reference"]["accepted"]["old"][0] = False
    if bad == "weight":
        w["identifiers"][0] = "0" * 64
    if bad == "answer":
        q["output"] = "  right"
    if bad == "work":
        r["work"]["decode_positions"] = 14
    if bad == "off":
        s["decode_positions"] = False
    if bad == "budget":
        r["windows"]["max_generations"] = 2
    with pytest.raises(ValueError):
        verify_windows(r, r["trace"], panel, checks)


def test_query_mutation_stops():
    fold = Fold()

    def generate(prompts, original):
        fold.step += 1
        return ["answer"]

    net = SimpleNamespace(fold=fold, generate=generate, work=dict(decode_positions=0))
    with pytest.raises(RuntimeError, match="changed"):
        eq.confirm(
            net,
            sample([0] * 4, [1] * 4),
            dict(accepted={"old": [True] * 4}),
            {"old"},
            Config(checks_per_step=1),
            lambda: None,
            examples(),
            {},
            {},
        )


def test_hf_receiver_resume(tmp_path):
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
        for selector in ("receiver", "training_loss", "validation_loss"):
            actual = trial(Config(selector))
            for base, tracked in zip(baseline, actual, strict=True):
                assert base["steps"] == tracked["steps"]
                assert base["identifier"] == tracked["window"]["endpoint"]


def test_contrastive_family_fails_closed_on_both_sides():
    target = ["get", "set"] * 2
    # A permissive parser would accept a compound response for either side.
    after = ["get ", "get", "get set", "set"]
    check = lambda expected, y: expected in y.split()
    assert receiver_change("get", "get", "get set", check) == "equivalent"
    audit = eq.receiver_family(target, target, after, check)
    assert audit == dict(
        changes=["equivalent", "forgotten", "forgotten", "retained"],
        complete_before=True,
        complete_after=False,
        lost=2,
        gained=0,
        reversed=[1],
        ambiguous=[2],
    )
    restored = eq.receiver_family(target, after, target, check)
    assert restored["complete_after"] and restored["gained"] == 2
    for bad in [target[:2], list("abcd"), "abcd", [""] * 4]:
        with pytest.raises(ValueError):
            eq.receiver_family(bad, target, after, check)


def test_global_validation_loss_does_not_rerank_by_dev_accuracy():
    def score(selector, loss, hits):
        s = sample([2] * 4, [1] * 4, loss)
        e = dict(
            window=dict(reference=s, samples=[s], local=1, readings=[dict(loss=0.1)])
        )
        return tracking.rank_nominee((hits,), e, {"old"}, Config(selector).selector)

    for name in ("receiver", "training_loss", "validation_loss"):
        assert score(name, 0.2, 8) > score(name, 0.1, 7)
    assert score("global_validation_loss", 0.2, 8) < score(
        "global_validation_loss", 0.1, 7
    )


def test_recount_integrity():
    from pathlib import Path
    import json
    import runpy

    root = Path(__file__).resolve().parents[1]
    recount = runpy.run_path(str(root / "examples/equivalence105/recount.py"))[
        "recount"
    ]
    data = json.loads((root / "benchmarks/equivalence105.json").read_text())
    assert set(recount(data)) == {"training_loss", "validation_loss"}
    data["runs"]["1051-receiver"]["receiver_positions"] += 1
    with pytest.raises(ValueError, match="budget"):
        recount(data)
