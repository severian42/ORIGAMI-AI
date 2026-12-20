import json
from dataclasses import FrozenInstanceError
import numpy as np
import pytest
from origami import Budget, Relation, RelationMemory, Question, fit_direction
from origami.intrinsic import Readout, Profile
from origami.intrinsic.control import decide
from origami.intrinsic.cli import main
from origami.intrinsic.offline import demo

P = "a" * 64
A = Relation(P, (0.85,) * 16)
B = Relation(P, (0.1,) * 16)
BOOK = RelationMemory().put("left", A).put("right", B)
Q = Question("left", "right")


def test_snapshots(tmp_path):
    f = tmp_path / "private.json"
    BOOK.save(f)
    with pytest.raises(FileExistsError):
        BOOK.save(f)
    assert (f.stat().st_mode & 0o077) == 0
    assert RelationMemory.load(f) == BOOK
    with pytest.raises(KeyError):
        BOOK.put("left", B)
    new = BOOK.put("left", B, replace=True).without("right")
    new.save(f, replace=True)
    assert RelationMemory.load(f) == new and BOOK.get("left") == A
    with pytest.raises(FrozenInstanceError):
        A.profile = P
    data = json.loads(f.read_bytes())
    data["payload"]["rows"][0][2][0] = 0.99
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        RelationMemory.load(f)
    with pytest.raises(ValueError):
        BOOK.put("wrong", Relation("b" * 64, (0,) * 16))


@pytest.mark.parametrize("arg", [float("inf"), -1, None, float("nan"), True])
def test_limits(arg):
    with pytest.raises(ValueError):
        Budget(min_margin=arg)
    with pytest.raises(ValueError):
        Budget(attempts=arg)
    with pytest.raises(ValueError):
        Question("a", arg)


@pytest.mark.parametrize("name", ["", "not valid", "../local", "x" * 98, "a/b"])
def test_keys(name):
    with pytest.raises(ValueError):
        BOOK.put(name, A)


def read_sequence(seq):
    data = iter(seq)

    def run(values, prompts, mode):
        w, m = next(data)
        return Readout(
            w, m, dict(encoder=0, reader=56, suffix=56, emissions=2), 0.0, mode
        )

    return run


OK = ((" Yes", " No"), (2.0, -3.0))
BAD = ((" No", " Yes"), (-2.0, 3.0))
CONFLICT = ((" Yes", " Yes"), (2.0, 3.0))
WEAK = ((" Yes", " No"), (0.01, -2.0))
OTHER = ((" A", " Yes"), (-1.0, 2.0))


@pytest.mark.parametrize(
    "reads,action,reason",
    [
        ([OK], "preserve", "consistent"),
        ([CONFLICT, OK], "reconstruct", "contradiction"),
        ([OTHER, WEAK, OK], "retry", "invalid_token"),
        ([BAD, BAD, BAD], "abstain", "score_conflict"),
        ([WEAK, OTHER, CONFLICT], "abstain", "weak_read"),
    ],
)
def test_feedback(reads, action, reason):
    d = decide(BOOK, Q, P, Budget(), read_sequence(reads))
    assert d.trace[0].reason == reason and d.work["emissions"] == 2 * len(reads)
    assert d.action == action and d.answer == ("Yes" if reads[-1] == OK else None)
    assert d.work["reader"] == 56 * len(reads)


def test_missing_ambiguous_and_budget():
    for b in (BOOK.without("left"), BOOK.put("right", A, replace=True)):
        r = decide(b, Q, P, Budget(), read_sequence([]))
        assert r.action == "need_evidence" and r.work["reader"] == 0
    with pytest.raises(ValueError):
        decide(BOOK, Q, "wrong", Budget(), None)
    for cap in (0, 1, 2):
        r = decide(BOOK, Q, P, Budget(attempts=cap), read_sequence([BAD] * cap))
        assert (
            r.reason == "budget_exhausted" and r.answer is None and len(r.trace) == cap
        )


def test_selective_input():
    def check(v, p, mode):
        assert len(v) == 1 and mode == "local"
        return read_sequence([OK])(v, p, mode)

    for mem in (BOOK, BOOK.without("right")):
        r = decide(mem, Question("left", 4), P, Budget(check_text=False), check)
        assert r.answer == "Yes" and r.addresses == ("left",)


@pytest.mark.skipif(not __import__("os").getenv("ORIGAMI_PROFILE_DIR"), reason="optional RC1 calibration pack")
def test_cpu_profiles():
    assert demo()["synthetic_joint_recovery"]["correct"] == 48
    m = Profile()
    r = m.recover([0.45] * 35)
    assert 0 <= r.score <= 9
    assert np.array_equal(m.vectors(r, r)[0], m.vectors(r)[0])
    assert not m.vectors(r)[1].any()
    with pytest.raises(ValueError):
        Profile("lfm").vectors(r)
    with pytest.raises(ValueError):
        m.recover([float("nan")] * 35)
    with pytest.raises(ValueError):
        fit_direction(np.zeros((1, 2, 2, 15)), [1], None, None)


def test_offline_cli(capsys):
    main(["demo"])
    assert json.loads(capsys.readouterr().out)["model_calls"] == 0
    main(["profiles"])
    assert set(json.loads(capsys.readouterr().out)) == {"smol", "lfm"}


def test_missing_file(tmp_path):
    with pytest.raises(SystemExit) as err:
        main(["decide", str(tmp_path / "nothing"), "a", "--right", "b"])
    assert err.value.code == 2
