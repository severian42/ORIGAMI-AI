"""No inference service, ML frameworks or executable submissions required."""

import sqlite3
import pytest

from origami import CodingEngineer, Draft, Evolve


def book(tmp_path, scope="local@1"):
    return Evolve.engineer(tmp_path / "jobs.sqlite", scope=scope)


def simple(b, key, source="x", **kwargs):
    return b.solve(
        key,
        ["one"],
        draft=lambda *_: Draft(source, 3, 0.5),
        verify=lambda s: "pass" if s else "empty",
        evidence=key + "-test",
        **kwargs,
    )


def uncertain(b, key="migration", **kwargs):
    cfg = dict(
        family="window",
        probes={"sample": 3, "short": 1, "big": 5},
        predict=lambda src, qs: [src if q != "sample" else "same" for q in qs],
        observe=lambda key: "right",
        verify=lambda s: "pass",
        draft=lambda k, n: Draft(k, 3),
        evidence=key + "-test",
    )
    cfg.update(kwargs)
    return b.solve(key, ["left", "right"], **cfg)


def test_cold_learning(tmp_path):
    b = book(tmp_path)
    assert isinstance(b, CodingEngineer) and not b.replay(None)["ok"]
    first = uncertain(b)
    assert first["observation"]["key"] == "short"
    assert first["cost"]["predictions"] == 6
    cold = book(tmp_path)
    assert cold.recall("migration") == "right"
    nxt = uncertain(cold, "other")
    assert nxt["observation"]["from_history"] and nxt["cost"]["predictions"] == 2
    assert cold.progress()["totals"]["reads"] == 2
    assert cold.progress()["tokens_per_success"] == 6
    assert cold.replay(lambda k, s: "pass")["ok"]
    assert not cold.replay(lambda k, s: True)["ok"]
    with pytest.raises(ValueError):
        book(tmp_path, "other@2")
    with pytest.raises(ValueError):
        uncertain(b)
    with pytest.raises(ValueError):
        uncertain(b, "new", evidence="migration-test")


def test_wrong_old_question_falls_back(tmp_path):
    b = book(tmp_path)
    uncertain(b)
    result = uncertain(
        b, "next", predict=lambda s, qs: [s if k == "big" else "same" for k in qs]
    )
    assert result["observation"]["key"] == "big"
    assert result["cost"]["predictions"] == 6
    assert result["cost"]["reads"] == 1
    assert result["status"] == "verified"


def test_unauthorized_and_stale_source(tmp_path):
    b = book(tmp_path)
    simple(b, "helper")
    for key, parent in [("compose", "helper"), ("nested", "compose")]:
        v = simple(b, key, parts={"one": [parent]}, compose=lambda _, s: s[0] + "z")
        assert v["cost"]["calls"] == 0 and v["parents"] == [parent]
    assert b.recall("nested") == "xzz"
    assert len(b.lessons({"helper": "write a function"})) == 1
    assert b.retire("helper", reason="superseded")["retired"] == [
        "compose",
        "helper",
        "nested",
    ]
    assert not book(tmp_path).recall("nested")
    with pytest.raises(KeyError):
        b.lessons({"nested": "attempt"})
    with pytest.raises(ValueError):
        simple(b, "helper")
    assert simple(b, "helper-v2")["status"] == "verified"


@pytest.mark.parametrize(
    "overrides,reason",
    [
        (dict(budget=0), "no_affordable_evidence"),
        (dict(observe=lambda k: 1 / 0), "investigation_error"),
        (dict(observe=lambda k: None), "contradiction"),
        (dict(policy="fixed"), "indistinguishable"),
        (dict(predict=lambda s, qs: []), "investigation_error"),
        (dict(token_limit=2), "token_overrun"),
        (dict(token_limit=3), "tokens_exhausted"),
        (dict(verify=lambda s: True), "verification_error"),
        (dict(verify=lambda s: "bad_order"), "verification/bad_order"),
        (dict(draft=lambda *_: Draft("", 0)), "no_program"),
    ],
)
def test_closed(tmp_path, overrides, reason):
    b = book(tmp_path)
    r = uncertain(b, **overrides)
    assert r["diagnosis"] == reason
    assert r["status"] != "verified" and b.recall("migration") is None
    assert "source" not in r and r["cost"]["reads"] <= 1
    if "observe" in overrides:
        assert r["cost"]["reads"] == 1


@pytest.mark.parametrize("arg", [dict(known="left"), dict(equivalent=True)])
def test_no_unnecessary_read(tmp_path, arg):
    b = book(tmp_path)
    r = uncertain(b, **arg)
    assert r["cost"]["reads"] == 0 and r["cost"]["checks"] == 1
    assert r["cost"]["calls"] == 1


def test_assessment(tmp_path):
    b = book(tmp_path)

    def check(old, new, uses=12):
        return b.assess(
            old,
            new,
            required=["novel"],
            setup=5,
            old_cost=2,
            new_cost=1,
            uses=uses,
            evidence="held",
        )

    before = dict(old=True, novel=False)
    won = dict(old=True, novel=True)
    assert check(before, dict(old=False, novel=True))["action"] == "preserve"
    assert check(before, won, 5)["action"] == "retain_memory"
    assert check(before, won)["action"] == "consider_consolidation"
    assert b.progress()["active"] == 0
    with pytest.raises(ValueError):
        check(before, dict(novel=True))
    with pytest.raises(ValueError):
        check(before, dict(old=True, novel=1))


def test_detect_tamper(tmp_path):
    b = book(tmp_path)
    simple(b, "job")
    with sqlite3.connect(tmp_path / "jobs.sqlite") as db:
        db.execute("UPDATE events SET body='{}' WHERE n=2")
    with pytest.raises(ValueError):
        b.recall("job")


def test_callback_cannot_mutate_book(tmp_path):
    b = book(tmp_path)
    result = uncertain(b, observe=lambda _: simple(b, "reentrant"))
    assert result["diagnosis"] == "investigation_error"
    assert b.progress()["attempts"] == 1


def test_diagnose():
    yes = {"paid": [1], "unpaid": []}
    no = {"paid": [1], "unpaid": [1]}
    test = CodingEngineer.diagnose
    assert test(yes, no, no)["diagnosis"] == "matches_rival"
    assert test(yes, no, yes)["diagnosis"] == "preserve"
    assert test(yes, yes, yes)["diagnosis"] == "need_contrast"
    assert test(yes, no, dict(no, paid=[True]))["diagnosis"] == "common_failure"
    assert test(yes, no, dict(no, unpaid=[0]))["diagnosis"] == "boundary_failure"
    with pytest.raises(ValueError):
        test(yes, no, {})


def test_private_report(tmp_path):
    b = book(tmp_path)
    simple(b, "<script>alert(1)</script>", source="secret-text")
    path = tmp_path / "report.html"
    assert b.workbench(path) == b.progress()["head"]
    text = path.read_text(encoding="utf-8")
    assert (
        "<script>" not in text
        and "&lt;script&gt;" in text
        and "secret-text" not in text
    )
    with pytest.raises(FileExistsError):
        b.workbench(path)
