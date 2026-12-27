"""Offline receiver diagnostics, counterfactual budgets and decision replay."""

from copy import deepcopy

import numpy as np
import pytest
from origami import EvolveJob
from origami.evolve import inheritance as policy
from origami.evolve.job_cli import inheritance_starter, main
from origami.evolve.job import _open
from origami.evolve.continual import parent, action_for


def evidence(left=2.0, right=2.0, nll=0.75):
    return dict(norm=0.02, pairs=[[dict(margin=v, nll=nll) for v in (left, right)]])


def test_matched_nll_distinguishes_response_from_bias():
    rows = {k: evidence(4.0, -4.0) for k in policy.ACTIONS}
    rows["both"] = evidence()
    assert policy.decide(rows, "pilot_ce", 0.1)["action"] == "neither"
    assert policy.decide(rows, "predictive", 0.1)["action"] == "both"
    for trial in rows.values():
        pairs = trial["pairs"]
        v = policy.contrasts(pairs)
        assert v["weakest"] == v["signal"] - v["bias"]
        assert policy.loss(pairs, "predictive") == policy.loss(
            [pairs[0][::-1]], "predictive"
        )
    assert policy.contrasts(rows["neither"]["pairs"])["signal"] == 0.0


@pytest.mark.parametrize("best", policy.ACTIONS)
def test_all_four_outcomes_are_reachable(best):
    rows = {k: evidence() for k in policy.ACTIONS}
    rows[best] = evidence(4.0, 4.0)
    assert policy.decide(rows, "predictive", 0.1)["action"] == best
    rows[best]["norm"] = 0.2
    assert policy.decide(rows, "predictive", 0.1)["scores"][best] is None
    d = policy.decide(rows, "predictive", 0.01)
    assert d["action"] == "neither" and d["abstain"]
    rows[best]["pairs"][0][0]["nll"] = float("nan")
    with pytest.raises(ValueError):
        policy.decide(rows, "predictive", 0.1)
    del rows[best]
    with pytest.raises(ValueError):
        policy.decide(rows, "predictive", 0.1)


def test_conditional_loss_is_calculated_from_log_odds():
    # Equal odds cost log(2). Preferring the same token twice is worse.
    tied = policy.contrasts(evidence(0.0, 0.0)["pairs"])
    biased = policy.contrasts(evidence(1000.0, -1000.0)["pairs"])
    assert tied["conditional_nll"] == pytest.approx(np.log(2.0))
    assert biased["conditional_nll"] == pytest.approx(500.0)


def test_pilot_pairs_and_opposite_token_order():
    a, b = policy.split(20, 3)
    assert (
        len(b) == 4 and not set(a) & set(b) and sorted(a + b) == list(range(0, 20, 2))
    )

    class Reader:
        backend = "mlx"

        def _teacher(self, pairs):
            # Same two-token prefix, two different third tokens, shared stop.
            p = np.full((2, 4, 5), -3.0)
            p[0, 2, 1] = -1.0
            p[1, 2, 2] = -0.5
            return [p]

    pair = [([3], [0, 3, i, 4]) for i in [1, 2]]
    assert policy.read(Reader(), pair) == [
        [dict(margin=2.0, nll=2.5), dict(margin=2.5, nll=2.375)]
    ]


def test_starter_requires_explicit_opt_in(tmp_path):
    path = tmp_path / "custom.json"
    assert main(["init", str(path), "--inheritance", "predictive"]) == 1
    assert not path.exists()
    assert main(["init", str(path), "--continual", "--inheritance", "predictive"]) == 0
    job = EvolveJob.from_json(path)
    assert (
        len(job.inspect()["skills"]) == 2
        and job.settings["inheritance"] == "predictive"
    )
    for change in [dict(steps=9), dict(rounds=1), dict(mode="benchmark")]:
        s = deepcopy(job.spec)
        s["settings"].update(change)
        with pytest.raises(ValueError):
            EvolveJob(s)
    for name in ("pilot_ce", "weights", "examples", "recent", "reset"):
        assert inheritance_starter(name).settings["inheritance"] == name


def test_same_recent_parent_controls_and_legacy_benchmark():
    h = [
        dict(
            name=name,
            axes=[axis],
            arms={
                k: dict(effective_norm=0.04, dev=dict(n=4, correct=4, both=2))
                for k in ("weights", "full")
            },
        )
        for name, axis in [("first", [1.0, 0.0]), ("last", [0.0, 1.0])]
    ]
    cfg = inheritance_starter("predictive").settings
    for name in ("pilot_ce", "predictive", "examples", "weights", "recent"):
        item = parent(h, [[1.0, 0.0]], "full", 1, dict(cfg, inheritance=name))
        assert item["name"] == "last" and action_for(name, None, None) == "neither"
    assert parent(h, [[1.0, 0.0]], "weights", 1, cfg)["name"] == "first"
    assert action_for("weights", h[0], None) == "weights"
    assert action_for("recent", h[0], None) == "both"
    assert action_for("examples", h[0], None) == "examples"
    assert action_for("predictive", h[0], dict(action="neither")) == "neither"


def test_real_gradients_restore_and_recount(tmp_path):
    pytest.importorskip("torch")
    from test_job50 import trial
    from test_generative import tiny

    spec = trial().spec
    spec["schema"] = "origami.job/2"
    spec["settings"].update(
        mode="adaptive", review_budget=0, inheritance="predictive", steps=10, rounds=2
    )
    for s in spec["skills"]:
        s["probe"] = []
    job = EvolveJob(spec)
    cfg = job.settings
    with _open(tiny(tmp_path), "hf", cfg) as net:
        base = net.fold.snapshot()
        initial = net.fold.identifier()
        old = spec["skills"][0]["teach"][:2]
        rows = policy.encode(net, old)
        net._step(rows, rows, net._teacher([rows])[0], None, 1, net._optimizer())
        assert net.fold.identifier() != initial
        previous = net.fold.snapshot()
        teach = spec["skills"][1]["teach"]

        def run(check=lambda: None):
            return policy.forecast(net, base, previous, teach, old, cfg, check)

        record = run()
        assert net.fold.identifier() == initial and record["work"]["updates"] == 8
        assert policy.verify(record, len(teach), cfg) == record["action"]
        assert set(policy.diagnostics(record)["trials"]) == set(policy.ACTIONS)
        assert run()["scores"] == record["scores"]
        for field in ("action", "batches", "seconds", "scores", "work", "readings"):
            r = deepcopy(record)
            if field == "action":
                r[field] = "bad"
            if field == "seconds":
                r[field] = -1
            if field == "batches":
                r[field][0][0] = r["hold_pairs"][0]
            if field == "scores":
                r[field]["neither"] = -2
            if field == "work":
                r[field]["updates"] = 7
            if field == "readings":
                r[field]["neither"]["pairs"][0][0]["nll"] += 1
            with pytest.raises(ValueError):
                policy.verify(r, len(teach), cfg)
        stop_at = net.work["updates"] + 5

        def stop():
            if net.work["updates"] >= stop_at:
                raise TimeoutError()

        with pytest.raises(TimeoutError):
            run(stop)
        assert net.fold.identifier() == initial


def test_real_parent_is_debited_and_verified(tmp_path):
    """Use a real adapter and a controlled eligible parent to exercise the child path."""
    pytest.importorskip("torch")
    import hashlib
    from test_job50 import trial
    from test_generative import tiny
    from origami.evolve.continual import develop, verify_event
    from origami.evolve.job import _key
    from origami.evolve.episodes import encode

    spec = trial().spec
    spec["schema"] = "origami.job/2"
    spec["settings"].update(
        mode="adaptive", review_budget=0, inheritance="predictive", steps=10, rounds=2
    )
    for s in spec["skills"]:
        s["probe"] = []
    cfg = EvolveJob(spec).settings
    folder = tmp_path / "branches"
    folder.mkdir()
    with _open(tiny(tmp_path), "hf", cfg) as net:
        base = net.fold.snapshot()
        old = spec["skills"][0]["teach"][:2]
        rows = encode(net, old)
        net._step(rows, rows, net._teacher([rows])[0], None, 1, net._optimizer())
        tag = net.fold.identifier()
        binding = _key([net.profile, "parent", "full", tag])
        path = folder / (binding + ".safetensors")
        net.fold.export(path, audit_digest=binding)
        previous = dict(
            id=tag,
            binding=binding,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            dev=dict(correct=2, both=1, n=2),
            effective_norm=net.fold.relative(),
        )
        history = [dict(name="parent", arms=dict(full=previous), replay=old)]
        child = spec["skills"][1]
        child.pop("test")

        def check(extra=0):
            assert net.work["updates"] + extra <= 20

        event = develop(net, base, child, history, cfg, folder, None, check)
        arm = event["arms"]["full"]
        assert arm["work"]["updates"] == 18 == net.work["updates"]
        assert len(arm["rounds"]) == 1 and arm["forecast"]["work"]["updates"] == 8
        assert arm["carry"] == arm["forecast"]["action"]
        verify_event(child, event, history, cfg, None)
        bad = deepcopy(event)
        bad["arms"]["full"]["carry"] = "wrong"
        with pytest.raises(ValueError, match="inheritance"):
            verify_event(child, bad, history, cfg, None)
        bad = deepcopy(event)
        bad["arms"]["full"]["seconds"] = 0
        with pytest.raises(ValueError, match="Uncharged"):
            verify_event(child, bad, history, cfg, None)
