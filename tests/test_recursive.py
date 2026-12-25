"""Independent checks for the three bounded loops."""

from itertools import product
import json
import shutil
import pytest
from origami.evolve import (
    ProbeSpace,
    Strategy,
    GitVerifier,
    RecursiveLearner,
    RSI,
    validate_report,
)
from origami.evolve.recursive import utility, _mix
from origami.evolve.evidence import digest_report


def test_decision_risk_by_enumeration():
    profiles = {
        str(i): list(bits) for i, bits in enumerate(product([False, True], repeat=4))
    }
    mass = {k: int(k) for k in profiles}
    costs = {k: 1 + int(k) for k in profiles}
    session = ProbeSpace(profiles, costs=costs, importance=mass).experiment()
    live = list(range(4))

    def risk(group):
        return sum(
            mass[k] * min(sum(row[i] != a for i in group) for a in [False, True])
            for k, row in profiles.items()
        ) / sum(mass.values())

    for key in ("1", "2", "3"):
        for k, v in session.values().items():
            sides = [[i for i in live if profiles[k][i] == a] for a in [True, False]]
            assert v == pytest.approx(
                (risk(live) - sum(map(risk, sides))) / len(live) / costs[k], abs=1e-12
            )
        session.observe(key, False)
        live = [i for i in live if not profiles[key][i]]
        assert session.remaining == len(live)


def test_inquiry_limits_and_abstention():
    s = ProbeSpace(
        {"easy": [True, True], "separator": [True, False], "alias": [False, True]},
        costs=dict(easy=1, separator=1, alias=10),
    )
    session = s.experiment()
    assert session.ask() == "separator"
    session.observe("easy", False)
    assert session.remaining == 0 and session.ask() is None
    with pytest.raises(ValueError):
        session.observe("easy", True)
    assert s.experiment().remaining == 2
    for bad in ({}, {"a": [1]}, {"a": []}, {"a": [True] * 129}):
        with pytest.raises(ValueError):
            ProbeSpace(bad)
    with pytest.raises(ValueError):
        Strategy([1, 0, 0, 0, float("nan")])
    with pytest.raises(ValueError):
        ProbeSpace({"a": [True]}, costs={"a": 0})


@pytest.mark.skipif(not shutil.which("git"), reason="Requires git")
def test_discover_counterexamples_with_git():
    contract = {"build/item": True, "README.md": False}
    with GitVerifier({"ignore": contract}, limit=6) as git:
        assert git.suggest_probe("ignore", ["build", "build/"]) == "build"
        assert git.suggest_probe("ignore", ["/build/", "build/"]) == "src/build/item"
        assert git.suggest_probe("ignore", ["**/build/", "build/"]) is None
        assert contract == git.contracts["ignore"] and git.executions == 6
        with pytest.raises(RuntimeError):
            git.suggest_probe("ignore", ["build", "build/"])


def test_router_and_credit():
    assert _mix([0] * 3) == _mix([1] * 3)
    assert _mix([0, 0, 1]).rehearsal == "adaptive"
    assert _mix([1, 0, 0]).weights[2] > 0.95
    assert _mix([0, 1, 0]).counterfactual > 0.45

    def r(b, c):
        return dict(retained=dict(target=dict(n=4, pairs=2, both=b, correct=c)))

    assert utility([r(0, 2), r(2, 4)]) == 0.5625
    with pytest.raises(ValueError):
        utility([r(2, 3)])
    t = RSI.example()
    p = ProbeSpace({x["pair"]: [False, True] for x in t.lesson()["discover"]})
    with pytest.raises(ValueError, match="disjoint"):
        RecursiveLearner.fit("unused", [(t, p)] * 2, out="unused")


def test_three_loops_real_cpu_and_tamper(tmp_path, monkeypatch):
    from test_rsi import tiny_case
    from origami.evolve import Evolve

    t, path, cfg = tiny_case(tmp_path)

    def variant(prefix):
        d = t.lesson()
        d["settings"].update(cfg)
        for rows in [
            d["lessons"],
            d["discover"],
            d["calibration"],
            d["validation"]["target"],
            d["test"]["target"],
        ]:
            for x in rows:
                x["prompt"] = prefix + " " + x["prompt"]
        return RSI(d), ProbeSpace({r["pair"]: [True, False] for r in d["discover"]})

    a, b, c = map(variant, ["red", "blue", "green"])
    dest = tmp_path / "train"
    with monkeypatch.context() as patch:

        def no_audit(*a, **kw):
            raise AssertionError("Test data opened")

        patch.setattr(Evolve, "audit", no_audit)
        learner = RecursiveLearner.fit(path, [a, b], out=dest, device="cpu")
    from origami.cli import main

    assert main(["rsi", "verify-sources", str(dest)]) == 0
    frozen = RecursiveLearner.load(dest / "recipe.json")
    assert learner.strategy == frozen.strategy
    assert frozen.verify_sources(dest)["updates"] == 16
    with pytest.raises(ValueError, match="overlap"):
        learner.run(path, *a, out=tmp_path / "bad")
    d = c[0].lesson()
    d["settings"]["min_accuracy"] = 0.1
    with pytest.raises(ValueError, match="settings"):
        learner.run(path, RSI(d), c[1], out=tmp_path / "bad")
    taskfile = tmp_path / "new.json"
    probefile = tmp_path / "probes.json"
    taskfile.write_text(json.dumps(c[0].lesson()))
    probefile.write_text(
        json.dumps(
            dict(profiles={x["pair"]: [True, False] for x in c[0].lesson()["discover"]})
        )
    )
    assert (
        main(
            [
                "rsi",
                "transfer",
                str(dest),
                str(taskfile),
                str(probefile),
                "--out",
                str(tmp_path / "cli"),
                "--model",
                str(path),
                "--device",
                "cpu",
            ]
        )
        == 2
    )
    output = tmp_path / "transfer"
    result = frozen.run(path, *c, out=output, device="cpu", control="frozen")
    assert c[0].verify_run(output)["integrity"] == "bound"
    report = result["report"]
    assert report["guidance"]["inquiry"]["frozen"]
    report["rounds"][0]["review"]["probes"][0]["score"] += 1
    with pytest.raises(ValueError):
        validate_report(report)
    doc = json.loads((dest / "recipe.json").read_text())
    doc["state"]["history"][0]["utilities"][0] = 0.93
    doc["sha256"] = digest_report(doc["state"])
    fake = dest / "changed.json"
    fake.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        RecursiveLearner.load(fake)
    changed = dest / "source-0-1" / "decision.json"
    doc = json.loads(changed.read_text())
    doc["seconds"] += 1
    changed.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        frozen.verify_sources(dest)


def test_oracle_disagreement_and_question_cost():
    decision = ProbeSpace(
        {
            "urgent": [True, True, False, False],
            "cheap": [False, False, True, True],
            "distractor": [True, False, True, False],
        },
        importance={"urgent": 1, "cheap": 0, "distractor": 0},
        costs={"urgent": 10, "cheap": 1, "distractor": 1},
    ).experiment()
    # The cheapest test for the urgent decision has no direct payoff.
    assert decision.ask() == "cheap"
    assert decision.values() == {"urgent": 0.05, "cheap": 0.5, "distractor": 0.0}
    decision.observe("cheap", True)
    assert decision.ask() is None and decision.remaining == 2


def test_cli_learn_input_and_probe_schema(tmp_path):
    from origami.cli import main

    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(SystemExit):
        main(
            [
                "rsi",
                "learn",
                "--model",
                "unused",
                "--out",
                str(tmp_path / "new"),
                "--source",
                str(bad),
                str(bad),
            ]
        )
    assert not (tmp_path / "new").exists()
    filename = tmp_path / "example.json"
    assert main(["rsi", "init", str(filename)]) == 0
    with pytest.raises(SystemExit):
        main(
            [
                "rsi",
                "run",
                str(filename),
                "--mode",
                "inquiry",
                "--probes",
                str(bad),
                "--model",
                "unused",
                "--out",
                str(tmp_path / "new"),
            ]
        )
    assert not (tmp_path / "new").exists()
