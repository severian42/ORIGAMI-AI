"""Public NEXUS workflows must never turn old observations into fresh exams."""

import hashlib
import json

import pytest

from test_nexus11 import lesson, row, session


def trained():
    n = session()
    n.learn([row(30, "protect", "guard")])
    assert n.learn(lesson())["decision"] == "consolidate"
    return n


def panel(start=40):
    return [row(i, "test", k) for k in ("copy", "guard") for i in range(start, start + 4)]


def replay(n, path):
    return session().restore(path, sha256=n.save(path))


def interrupted(*_):
    raise RuntimeError("interrupted")


def test_undo_rejected_lesson_replay_and_export(tmp_path):
    n = trained()
    original = n.history
    rejected = [row(i + 10, g["role"]) for i, g in enumerate(lesson())]
    assert n.learn(rejected)["decision"] == "revert"
    with pytest.raises(ValueError, match="overlap"):
        n.qualify(panel(10))
    n.undo()
    assert n.history == original
    branch = replay(n, tmp_path / "private")
    # The rejected example itself is gone, only its normalized identity remains.
    assert "copy 10 yes" not in (tmp_path / "private").read_text()
    for m in (n, branch):
        with pytest.raises(ValueError, match="overlap"):
            m.qualify(panel(10))
        with pytest.raises(ValueError, match="qualification"):
            m.save(tmp_path / "unverified", serving=True)
    assert branch.qualify(panel())["passed"]
    path = tmp_path / "serving"
    saved = session().restore(path, sha256=branch.save(path, serving=True))
    assert saved.decide("new yes") == branch.decide("new yes")
    assert "exposure" not in path.read_text() and "reserved" not in path.read_text()
    with pytest.raises(ValueError, match="overlap"):
        replay(branch, tmp_path / "after").qualify(panel())


@pytest.mark.parametrize("source", ["prompt", "group"])
def test_normalization_and_partial_overlap_rejected_before_read(tmp_path, source):
    n = trained()
    n.learn([row(70, "teach")])
    n.undo()
    n = replay(n, tmp_path / "private")
    n.verify = n.read = lambda *_: pytest.fail("checked a reused panel")
    cases = panel()
    if source == "prompt":
        cases[0]["cases"][0]["prompt"] = "  ＣOPY   70 YES "
    else:
        cases[0]["group"] = "  ＣOPY-70  "
    with pytest.raises(ValueError, match="overlap"):
        n.qualify(cases)


def test_all_events_undone_still_pins_exposure(tmp_path):
    n = trained()
    old = tmp_path / "before"
    pin = n.save(old)
    n.learn([row(72, "teach")])
    n.undo()
    n.undo()
    n.undo()
    assert n.history == [] and n.weights is None
    with pytest.raises(ValueError, match="new session"):
        n.restore(old, sha256=pin)
    m = replay(n, tmp_path / "empty")
    for old in ([row(30, "protect", "guard")], lesson(), [row(72, "teach")]):
        with pytest.raises(ValueError, match="reused"):
            m.learn(old)
    m.learn([row(31, "protect", "guard")])
    assert m.learn(lesson("other"))["decision"] == "consolidate"


@pytest.mark.parametrize("stage", ["lesson", "store", "pilot", "qualification", "repair"])
def test_partial_failure_consumes_evidence_but_keeps_weights(tmp_path, stage):
    n = trained()
    prior = n.history
    rows = panel(70)
    if stage in ("pilot", "store"):
        n.verify = interrupted
    else:
        n.read = interrupted
    with pytest.raises(RuntimeError, match="interrupted"):
        if stage == "lesson":
            n.learn([row(70+i, g["role"]) for i, g in enumerate(lesson())])
        elif stage == "store":
            n.learn([row(70, "teach")])
        elif stage == "pilot":
            n.check_format([row(70, "pilot")], formats={"p": str}, generate=str, min_pairs=1)
        elif stage == "repair":
            n.isolate([row(70, "repair")])
        else:
            n.qualify(rows)
    assert n.history == prior
    m = replay(n, tmp_path / "failed")
    with pytest.raises(ValueError, match="overlap"):
        m.qualify(rows)
    assert m.qualify(panel())["passed"]


@pytest.mark.parametrize("multi", [True, False])
def test_failed_discovery_read_burns_unqueried_views(multi, tmp_path):
    from test_active112 import trained as isolated, create
    n = isolated()
    n.read = interrupted
    if multi:
        op, pool = "discover_views", [("east 49 50", "east 48 50")]
    else:
        op, pool = "discover", ["east 49 50", "east 48 50"]
    with pytest.raises(RuntimeError):
        getattr(n, op)(pool, review=interrupted)
    p = tmp_path / "record"
    m = create().restore(p, sha256=n.save(p))
    with pytest.raises(ValueError, match="exposed"):
        m.discover(["east 48 50"], review=interrupted)


def test_unresolved_contrast_and_reentrant_callback(tmp_path):
    n = trained()
    def verify_new(*_):
        for fn in (n.undo, lambda: n.save(tmp_path / "partial"), lambda: n.qualify(panel())):
            with pytest.raises(ValueError, match="in progress"):
                fn()
        return False

    n.verify = verify_new
    res = n.investigate([{"skill": "copy", "group": "investigation"}],
                        contrast=lambda _: ["copy 70 yes", "copy 70 no"])
    assert res["decision"] == "abstain"
    with pytest.raises(ValueError, match="overlap"):
        replay(n, tmp_path / "record").qualify(panel(70))


def test_course_cannot_reuse_retired_or_rendered_tests(tmp_path):
    from origami.api import Model
    (tmp_path / "m").mkdir()
    model = Model.load(tmp_path / "m", directory=tmp_path / "work", backend="hf")
    n = session()
    n.learn([row(30, "protect", "guard")])
    n.learn(lesson() + [row(11, "teach")])
    n.learn([row(70, "teach")])
    n.undo()
    with pytest.raises(ValueError, match="overlap"):
        n.course(model, test=[row(70, "test")])
    n.course(model, test=[row(80, "test")], render=lambda p: "cue " + p)
    m = replay(n, tmp_path / "record")
    with pytest.raises(ValueError, match="overlap"):
        m.qualify(panel(80))
    p = panel()
    p[0]["cases"][0]["prompt"] = "cue copy 80 yes"
    with pytest.raises(ValueError, match="overlap"):
        m.qualify(p)


def edited(n, path, edit):
    n.save(path)
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))
    return session().restore(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_legacy_journal_remains_inspectable_without_inventing_provenance(tmp_path):
    n = trained()
    m = edited(n, tmp_path / "old", lambda data: data.pop("exposure"))
    assert m.history == n.history and m.decide("new yes") == n.decide("new yes")
    for x in (m, replay(m, tmp_path / "resave")):
        with pytest.raises(ValueError, match="Legacy"):
            x.qualify(panel())
        with pytest.raises(ValueError, match="Legacy"):
            x.course(None, test=[row(90, "test")])
        with pytest.raises(ValueError, match="qualification"):
            x.save(tmp_path / "forbidden", serving=True)


@pytest.mark.parametrize("damage", [
    lambda d: d["exposure"]["entries"].pop(),
    lambda d: d["exposure"]["entries"][0]["keys"].pop(),
    lambda d: d["reserved"].clear(),
    lambda d: d["reserved"].append(1),
])
def test_damaged_history_rejected_even_with_new_pin(tmp_path, damage):
    n = trained()
    n.learn([row(70, "teach")])
    n.undo()
    with pytest.raises(ValueError):
        edited(n, tmp_path / "damaged", damage)
