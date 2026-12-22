"""Pre-commit invariants. No downloads or trained fixtures required."""

from types import SimpleNamespace
from importlib.resources import files
import json
import pytest
import numpy as np

from origami.learning import Preservation, GenerativeTrainer
from origami.learning.preservation import (
    PendingAdamW,
    Preflight,
    inverse_head,
    margins,
    summarize,
)


def test_contract():
    for cfg in [
        dict(policy="maybe"),
        dict(preview=0.0),
        dict(preview=float("nan")),
        dict(max_repair=True),
        dict(max_repair=0.11),
    ]:
        with pytest.raises(ValueError):
            Preservation(**cfg)
    with pytest.raises(ValueError):
        inverse_head([[1]], [1], [0], [np.inf], 1)


def test_dual_repair_matches_independent_primal_even_for_repeated_pairs():
    h = np.array([[1.0, 3], [1.0, 3], [2.0, -1.0]])
    target = np.array([0.2, 0.1, 0.5])
    ids, correction = inverse_head(h, [3, 3, 7], [7, 7, 9], target, 1)
    assert ids.tolist() == [3, 7, 9]
    s = np.array([[1, -1, 0], [1, -1, 0], [0, 1, -1]])
    a = np.asarray([np.outer(u, v).ravel() for u, v in zip(s, h)])
    lam = 1e-4 * (a * a).sum() / len(target)
    primal = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ target)
    np.testing.assert_allclose(primal, correction.ravel(), atol=1e-11)
    _, bounded = inverse_head(h, [3, 3, 7], [7, 7, 9], target, 0.001)
    assert np.linalg.norm(bounded) == pytest.approx(0.001)


def test_rival_and_weakest_position():
    t = pytest.importorskip("torch")
    gap, ix = margins(
        t.tensor([[2.0, 1.0, 0.0], [2.0, 1.0, 3.0], [1.0, 1.0, 0.0]]),
        t.tensor([0, 0, 0]),
    )
    assert ix[:2].tolist() == [1, 2]
    assert summarize(gap.numpy(), [2, 1]).tolist() == [-1, 0]


def test_adam_transaction():
    t = pytest.importorskip("torch")
    from copy import deepcopy

    live = t.nn.Linear(3, 2)
    control = deepcopy(live)
    ref = t.optim.AdamW(control.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
    stage = PendingAdamW(live, 0.01)
    for grad, accept in [(1.0, True), (-50.0, False), (-0.5, True)]:
        before = [p.detach().clone() for p in live.parameters()]
        for p, q in zip(live.parameters(), control.parameters()):
            p.grad = q.grad = t.full_like(p, grad)
        stage.propose()
        with pytest.raises(RuntimeError):
            stage.propose()
        stage.stage(0.25)
        for p, q, old, r in zip(live.parameters(), stage.params, before, stage.raw):
            assert t.equal(old, p)
            t.testing.assert_close(q, t.lerp(old, r, 0.25))
        stage.stage(1.0)
        stage.finish(accept)
        if accept:
            ref.step()
        for p, c, q in zip(live.parameters(), control.parameters(), stage.params):
            assert t.equal(c, p)
            for key, v in ref.state[c].items():
                assert t.equal(v, stage.opt.state[q][key])


@pytest.mark.parametrize(
    "policy,lr,choice",
    [
        ("predictive", 0.00075, "repair"),
        ("reverse", 0.00075, "preview"),
        ("backtrack", 0.00075, "half"),
        ("observe", 0.00075, "full"),
        ("reverse", 0.01, "skip"),
    ],
)
def test_known_crossing(policy, lr, choice):
    t = pytest.importorskip("torch")

    class Constant(t.nn.Module):
        def forward(self, input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=t.ones(*input_ids.shape, 1))

    net = t.nn.Module()
    net.config = SimpleNamespace(vocab_size=2)
    net.model = Constant()
    net.lm_head = t.nn.Linear(1, 2, bias=False)
    w = net.lm_head.weight
    w.data.copy_(t.tensor([[0.001], [0.0]]))

    def decode(rows, paths):
        paths.append([0])
        return ["ok"]

    trainer = SimpleNamespace(
        net=net, device="cpu", cfg=SimpleNamespace(steps=1, lr=lr), _decode=decode
    )
    guard = Preflight(
        trainer, Preservation(policy=policy), {"test": [([0], [0], "ok", None)]}
    )
    w.grad = t.tensor([[1.0], [-1.0]])
    original = w.detach().clone()
    read = guard.read

    def checked():
        assert t.equal(w, original)
        return read()

    guard.read = checked
    guard.step()
    r = guard.steps[0]
    assert r["forecast"][0] == pytest.approx(r["full"][0], abs=1e-8)
    assert r["full"][0] < 0 and r["action"] == choice
    assert (w[0] > w[1]).item() == (policy != "observe")
    if choice == "skip":
        assert t.equal(w, original) and not guard.tx.opt.state


def test_recorded_decisions_and_export_gate():
    from origami.workbench.app import page

    assert 'id="preserveReset"' in page()
    run = json.loads(
        files("origami.workbench").joinpath("preservation.json").read_text()
    )
    assert not {"profile", "base", "final", "old_base", "old_after"}.intersection(run)
    steps = run["preservation"]["steps"]
    assert len(steps) == 32
    assert any(
        r["action"] == "repair" and min(r["full"]) < 0 < min(r["alternative"])
        for r in steps
    )
    trainer = object.__new__(GenerativeTrainer)
    trainer._report = dict(
        audit=dict(
            target=dict(correct=1, n=1, initial=0, pairs=0),
            fact=dict(initial=1, lost=0),
        ),
        preservation=dict(selected_check=dict(code=dict(lost=1))),
    )
    assert not trainer.acceptance()["passed"]


def test_split_isolation(tmp_path):
    from test_generative import tiny, rows, cfg

    with GenerativeTrainer(tiny(tmp_path), device="cpu") as model:
        for opts in [
            dict(preservation=Preservation()),
            dict(protect={"math": rows(0)}, preservation=Preservation()),
        ]:
            with pytest.raises(ValueError):
                model.fit(
                    rows(0),
                    {"target": rows(4), "math": rows(8)},
                    replay=rows(12),
                    settings=cfg(),
                    **opts,
                )


def test_complete_decoder_commit_rollback_and_audit(tmp_path, monkeypatch):
    """Construct an answer with an explicit EOS. Use the real PyTorch forward path."""
    from test_generative import tiny, rows, cfg

    t = pytest.importorskip("torch")
    with GenerativeTrainer(tiny(tmp_path), device="cpu") as m:
        begin = m.tok.encode("48", add_special_tokens=False)
        answer = m.tok.encode("red", add_special_tokens=False)
        with t.no_grad():
            h = m.net.model(
                input_ids=t.tensor([begin + answer]), use_cache=False
            ).last_hidden_state[0]
            head = m.net.lm_head.weight
            head.zero_()
            head[[answer[0], m.tok.eos_token_id]] = t.linalg.pinv(h).T * 6
        m._base = m._snapshot()
        opts = dict(
            train=rows(0),
            monitor=dict(target=rows(4), older=rows(8)),
            replay=rows(12),
            settings=cfg(),
            preservation=Preservation(),
            protect=dict(older=[dict(prompt="48", answer="red")]),
        )
        r = m.fit(**opts)["preservation"]
        assert r["path_tokens"] == 2 and r["paths"] == [["older", 1]]
        assert r["passes"] == 7 and r["selected_check"]["older"]["correct"] == 1
        with pytest.raises(ValueError, match="overlap"):
            m.audit(dict(target=rows(16), older=opts["protect"]["older"]))
        m.restart()
        original = Preflight.step

        def interrupt(guard):
            original(guard)
            assert any(
                not t.equal(x, m._base[k]) for k, x in m.net.state_dict().items()
            )
            raise ArithmeticError("after commit")

        monkeypatch.setattr(Preflight, "step", interrupt)
        with pytest.raises(ArithmeticError, match="after commit"):
            m.fit(**opts)
        assert all(t.equal(x, m._base[k]) for k, x in m.net.state_dict().items())
        with pytest.raises(RuntimeError):
            m.report()


def test_public_study_fixture_boundaries(monkeypatch):
    from pathlib import Path

    ex = Path(__file__).resolve().parents[1] / "examples" / "generative"
    monkeypatch.syspath_prepend(str(ex))
    import cases, preserve_cases

    train, mon, replay = cases.training()
    rows = train + replay
    for data in [
        mon,
        cases.tests(),
        preserve_cases.protection(),
        preserve_cases.independent(),
    ]:
        rows += [r for v in data.values() for r in v]
    assert len(rows) == len({r["prompt"] for r in rows}) == 1116


def test_release_evidence_matches_claims():
    from pathlib import Path

    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks" / "preservation.json"
        ).read_text()
    )
    predicted = []
    direct = []
    for label in ["135M", "360M"]:
        d = data["models"][label]
        runs = d["methods"]["predictive"]["runs"]
        assert [r["seed"] for r in runs] == data["protocol"]["seeds"]
        for r in runs:
            detail = r["detail"]
            assert sum(detail["actions"].values()) == 32 and detail["path_flips"] == 0
            assert r["known_lost"] == 0
            assert all(d["comparisons"][str(r["seed"])].values())
            predicted.append(r)
        direct.append(d["direct_42"])
        for task, n in [("ARC-Easy", 570), ("ARC-Challenge", 299)]:
            for v in d["arc_42"][task].values():
                for k in ["base", "plain", "predictive"]:
                    a = v[k]
                    assert (
                        a["n"] == n
                        and a["initial"] - a["lost"] + a["gained"] == a["correct"]
                    )
                assert (
                    v["predictive"]["lost"]
                    == v["plain"]["lost"] - v["rescued"] + v["additional_losses"]
                )
    assert [
        sum(r["detail"]["predictions"]["forecast"][k] for r in predicted)
        for k in ["tp", "fp", "fn", "tn"]
    ] == [61, 1, 0, 3010]
    assert sum(r["passes"] for r in predicted) == 3
    assert sum(r["external_lost"] for r in predicted) == 3
    assert sum(d["sampled"] for d in direct) == 254
    assert sum(d["wrong_proposal"] for d in direct) == 31
    assert all(
        d["wrong_accepted"] == d["native_mismatches"] == d["disagreements"] == 0
        for d in direct
    )
