"""Controlled changes, no-change checks and acceptance failures without weights."""

import json
import numpy as np
import pytest

from origami import Runtime, AcceptanceSuite
from origami.portable.session import Session
from origami.cli import main
from origami.auditing import accept_cli


class Switch:
    depth, width, context = 8, 6, 2048
    fingerprint, device, dtype, kind = "fixture", "cpu", "float", "synthetic"
    stuck = False
    harm = False

    def encode(self, s):
        return list(s.encode())

    def decode(self, ids):
        return bytes(ids).decode()

    def run(self, ids, depths, edit, steps, *, positions=None):
        text = self.decode(ids)
        east = "A. East" in text
        order = 1 if east else -1
        v = np.array([1.0, 0.08 * order, 0, 0, 0, 0])
        z = np.zeros(256)
        if "Question: ..." not in text:
            v[2] = order * 0.17
            if "Unknown" not in text:
                west = "Completed West" in text and not self.stuck
                z[65] = order * (-1 if west else 1)
                if self.harm and "Completed West. Which" in text:
                    z[65] = order * (-0.1 if not edit else 1)
            if "Recheck the problem" in text:
                z[65] = order
        h = {i: v[None] for i in depths}
        return h, z, []


def test_paired_contract(tmp_path, monkeypatch):
    path = tmp_path / "contract.json"
    out = tmp_path / "report.json"
    assert main(["accept", "init", str(path)]) == 0
    raw = json.loads(path.read_text())
    raw["cases"].append(
        dict(id="tie", question="Unknown </script><script>bad", expected=None)
    )
    path.write_text(json.dumps(raw))
    suite = AcceptanceSuite.load(path)
    with Runtime(Session(Switch())) as bot:
        run = suite.run(bot)
        assert run.passed
        scores = run.inspect()
        assert (
            scores["presentations"] == 10 and scores["stages"]["answer"]["pairs"] == 2
        )
        assert scores["abstentions"] == 2 and not scores["missed_abstentions"]
        tie = bot.reflect("Unknown", ["East", "West"]).inspect()
        assert (
            tie["order_winners"] == ["East", "West"]
            and tie["order_disagreements"] == 1
            and tie["initial_tie"]
        )
        assert (
            tie["first_read"]
            == tie["balanced"]
            == tie["edited_native"]
            == tie["native"]
            == "East"
        )
        assert tie["proposal"] == tie["answer"] == ""
        assert "</script><script>bad" not in run.visualize()
        run.save(out)
        assert suite.verify(out).inspect() == scores
        with pytest.raises(FileExistsError):
            run.save(out)
        bot.session._backend.stuck = True
        failed = suite.run(bot)
        s = failed.inspect()
        assert not failed.passed and s["stable_wrong"] == ["switched", "control"]
        assert s["protected_failures"] == 2 and s["protected_harms"] == 0
        assert s["pairs"][1]["passed"] and not s["pairs"][0]["passed"]
        bot.session._backend.stuck = False
        bot.session._backend.harm = True
        s = suite.run(bot).inspect()
        assert s["protected_harms"] == 2 and not s["passed"]
        assert s["changes"][3]["harms"] >= 2
    assert main(["accept", "check", str(path), str(out)]) == 0
    monkeypatch.setattr(
        accept_cli, "autonomous", lambda *a, **kw: Runtime(Session(Switch()))
    )
    assert (
        main(["accept", "run", "mock", str(path), "--out", str(tmp_path / "p.json")])
        == 0
    )
    monkeypatch.setattr(Switch, "stuck", True)
    missed = tmp_path / "fail.json"
    assert (
        main(
            [
                "accept",
                "run",
                "mock",
                str(path),
                "--out",
                str(missed),
                "--html",
                str(tmp_path / "fail.html"),
            ]
        )
        == 1
    )
    assert main(["accept", "check", str(path), str(missed)]) == 1
    for change in (
        "missing",
        "duplicate",
        "work",
        "answer",
        "score",
        "contract",
        "order",
        "duration",
        "edit",
        "primary",
        "signal",
        "elapsed",
    ):
        body = json.loads(out.read_text())
        trials = body["results"]
        if change == "missing":
            trials.pop()
        if change == "duplicate":
            trials[1] = trials[0]
        if change == "work":
            trials[0]["reflection"]["work"]["prefills"] = 0
        if change == "answer":
            trials[0]["reflection"]["answer"] = "West"
        if change == "score":
            body["summary"]["passed"] = False
        if change == "contract":
            body["contract"]["cases"][0]["question"] = "Oops"
        if change == "order":
            trials[0]["reflection"]["trace"]["candidates"].reverse()
        if change == "duration":
            trials[0]["reflection"]["trace"]["primary_seconds"] = -1
        if change == "edit":
            trials[0]["reflection"]["trace"]["strength"] = 0
        if change == "primary":
            trials[0]["reflection"]["trace"]["primary_work"]["edits"] = 0
        if change == "signal":
            trials[0]["reflection"]["trace"]["edited"] = False
        if change == "elapsed":
            body["metadata"]["inference_seconds"] = -1
        corrupted = tmp_path / "altered.json"
        corrupted.write_text(json.dumps(body))
        with pytest.raises(SystemExit) as err:
            main(["accept", "check", str(path), str(corrupted)])
        assert err.value.code == 2


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        [["change", "a", "a"]],
        [["change", "a", "b"]],
        [["preserve", "a", "x"]],
        [["preserve", "a", "b"], ["preserve", "b", "a"]],
    ],
)
def test_invalid_contract(pairs):
    with pytest.raises(ValueError):
        AcceptanceSuite(
            choices=["a", "b"],
            cases=[dict(id=i, question=i, expected="a") for i in "ab"],
            pairs=pairs,
        )


def test_invalid_declarations(tmp_path):
    raw = tmp_path / "suite.json"
    accept_cli.example().save(raw)
    for invalid in (
        dict(id="control"),
        dict(question=""),
        dict(expected="hidden"),
        dict(protected=1),
        dict(protect=True),
        dict(expected=None, protected=True),
    ):
        obj = json.loads(raw.read_text())
        obj["cases"][0].update(invalid)
        with pytest.raises(ValueError):
            AcceptanceSuite(**obj)
    raw.write_text('{"pairs":[],"pairs":[]}')
    with pytest.raises(ValueError, match="Duplicate"):
        AcceptanceSuite.load(raw)
