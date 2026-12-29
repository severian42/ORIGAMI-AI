"""No outside checkpoint needed. Test the same update and refusal gates as NEXUS."""

import json
import numpy as np
import pytest
from origami.api import Nexus
from origami.nexus import Budget, Limits
from origami.nexus.learning import transition, fit
from origami.nexus.experience import prepare, feature


def row(i, role, skill="copy"):
    return dict(
        skill=skill,
        group=f"{skill}-{i}",
        role=role,
        cases=[dict(prompt=f"{skill} {i} {a}", answer=a) for a in ("yes", "no")],
    )


def lesson(skill="copy"):
    return [
        row(i, role, skill)
        for i, role in enumerate(("teach", "practice", "dev", "check"))
    ]


def verify(p, a):
    return p.endswith(" " + a)


def read(p):
    sign = 1 if verify(p, "yes") else -1
    return np.array([sign, 0]), np.array([0, -1]), 2


def session(**kw):
    return Nexus(read, identity="fixture", verify=verify, version="11", **kw)


def test_correction_and_pinned_replay(tmp_path):
    api = session()
    assert api.decide("copy unseen yes").answer == "no"
    api.learn([row(30, "protect", "guard")])
    log = api.learn(lesson())
    assert log["decision"] == "consolidate" and log["gate"]["new"]["pairs"] == 1
    log["gate"]["old"]["losses"] = 3
    assert api.history[1]["gate"]["old"]["losses"] == 0
    assert api.decide("copy unseen yes").answer == "yes"
    assert api.decide("copy unseen yes", min_margin=20).answer is None
    assert api.decide("copy unseen no").answer == "no"
    assert api.learn(lesson("more"))["reason"] == "no_pair_gain"
    with pytest.raises(ValueError):
        api.save(tmp_path / "no", serving=True)
    assert api.qualify(
        [row(i, "test", k) for k in ("copy", "guard", "more") for i in range(40, 44)]
    )["passed"]
    for name in ("journal", "receiver"):
        path = tmp_path / name
        pin = api.save(path, serving=name == "receiver")
        with pytest.raises(FileExistsError):
            api.save(path)
        reloaded = session().restore(path, sha256=pin)
        assert reloaded.decide("copy other yes") == api.decide("copy other yes")
        if name == "receiver":
            assert "copy" not in path.read_text()
            with pytest.raises(ValueError):
                reloaded.learn(lesson())
        with pytest.raises(ValueError):
            Nexus(read, identity="else", verify=verify, version="11").restore(
                path, sha256=pin
            )
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(ValueError):
            session().restore(path, sha256=pin)
    api.undo()
    assert api.weights is not None
    api.undo()
    assert api.weights is None
    api.undo()
    with pytest.raises(ValueError):
        api.undo()


def test_harm_veto(tmp_path):
    def conflicting(p):
        x, z, s = read(p)
        return (-x if p.startswith("old") else x), z, s

    n = Nexus(conflicting, identity="toy", verify=verify, version="1")
    n.learn([row(81, "protect", "old")])
    log = n.learn(lesson())
    assert log["reason"] == "old_loss" and log["gate"]["old"]["losses"] == 1
    assert n.weights is None
    with pytest.raises(ValueError):
        n.save(tmp_path / "bad", serving=True)
    with pytest.raises(ValueError):
        n.learn(lesson())


def test_budget_and_memory():
    n = session(budget=Budget(reads=0))
    assert n.learn(lesson())["decision"] == "abstain"
    assert n.learn(lesson()[:1])["decision"] == "store"
    assert n.decide("copy 0 yes").answer == "no"
    assert n.decide("copy 0 yes", memory=True).answer == "yes"
    assert n.decide("copy 0 yes ", memory=True).answer == "no"
    n.undo()
    assert n.decide("copy 0 yes", memory=True).answer == "no"
    for bad in (-1, True, 2**16):
        with pytest.raises(ValueError):
            Budget(reviews=bad)
    with pytest.raises(ValueError):
        Limits(swap_growth_gib=float("nan"))


def test_compile_and_isolation():
    rows = []
    for i in range(8):
        rows.append(
            dict(
                skill="name",
                group=str(i),
                messages=[{"role": "user", "content": f"accept {i}"}],
                correction="yes",
            )
        )
        rows.append(
            dict(
                skill="name",
                group=str(i),
                document=f"refusal {i}",
                request="accept?",
                outcome=False,
            )
        )
    a = Nexus.compile(iter(rows))
    b = Nexus.compile(reversed(rows))
    assert {g["role"] for g in a} == {"teach", "practice", "dev", "check"}
    assert {r["group"]: r["role"] for r in a} == {r["group"]: r["role"] for r in b}
    with pytest.raises(ValueError):
        Nexus.compile([row(5, "outside")])
    with pytest.raises(ValueError):
        Nexus.compile(rows[:-1])
    with pytest.raises(ValueError):
        Nexus.compile([row(1, "dev"), row(1, "check")])
    rows[2]["messages"][0]["content"] = " Ａccept   0 "
    with pytest.raises(ValueError):
        Nexus.compile(rows)


@pytest.mark.parametrize("bad", [None, 1, True, False, "yes"])
def test_insufficient_evidence_and_no_reads(bad):
    n = Nexus(
        lambda _: pytest.fail("read"),
        identity="t",
        verify=lambda p, a: bad,
        version="1",
    )
    with pytest.raises(ValueError):
        n.learn(lesson())
    assert not n.history


def test_math():
    pairs = prepare(lesson(), read, verify)
    w, _ = fit(pairs, np.zeros(2), True)
    assert np.allclose(w, [4 * 24 / 24.02, 0])
    for arr in ([0, 0], [1, np.nan]):
        with pytest.raises(ValueError):
            feature((arr, [0, 0], 0))
    seed = np.zeros(2)
    w, log = transition(seed, [], pairs)
    assert np.array_equal(seed, np.zeros(2)) and log["reviews"] == 1
    assert np.array_equal(w, transition(seed, [], pairs, mode="reset", matched=log)[0])


def test_hf_portable(tmp_path):
    from test_generative import tiny

    base = tiny(tmp_path)
    with Nexus.local(
        base,
        backend="hf",
        verify=verify,
        version="1",
        folder=tmp_path,
        labels=(" red", " blue"),
        limits=Limits(max_reads=1, disk_gib=1),
    ) as n:
        assert n.decide("red").answer in ("yes", "no", None)
        with pytest.raises(ValueError):
            n.decide("blue")
    assert Nexus.text(base, directory=tmp_path / "data", backend="hf") is not None


def test_reject_unsupported_inkling(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="inkling2_loop")))
    with pytest.raises(ValueError):
        Nexus.text(tmp_path, directory=tmp_path)


def test_verified_discovery():
    rows = [dict(skill="number", group=str(i)) for i in range(8)]

    def variants(e):
        return (e["group"] + " yes", e["group"] + " no")

    learner = session()
    assert learner.investigate(rows, contrast=variants)["decision"] == "consolidate"
    assert (
        Nexus(read, identity="t", verify=lambda p, a: False, version="1").investigate(
            rows, contrast=variants
        )["decision"]
        == "abstain"
    )


def test_bridge_approved_only(tmp_path):
    from origami.api import Model

    (tmp_path / "checkpoint").mkdir()
    model = Model.load(
        tmp_path / "checkpoint", directory=tmp_path / "task", backend="hf"
    )
    n = session()
    tests = [row(j, "test") for j in range(50, 55)]
    with pytest.raises(ValueError):
        n.course(model, test=tests)
    n.learn([row(401, "protect", "keep")])
    rows = lesson() + [row(i, "teach") for i in range(10, 15)]
    assert n.plan(rows) == dict(
        action="train", reads=18, checks=36, solves=3, training_rows=171
    )
    assert n.learn(rows)["decision"] == "consolidate"
    with pytest.raises(ValueError):
        n.course(model, test=[row(3, "test")])
    course = n.course(model, test=tests)
    assert len(course.spec["skills"][0]["test"]) == 10
    assert len(course.spec["protected"]) == 2
    assert "copy-3" not in json.dumps(course.spec)


def test_exact_storage_and_ambiguity():
    n = session()
    assert n.plan(lesson()[:1])["action"] == "store"
    assert n.plan([row(2, "dev")])["action"] == "abstain"
    assert n.plan([row(2, "protect")])["action"] == "protect"


def test_export_refuses_hidden_regression(tmp_path):
    def fragile(p):
        x, s, a = read(p)
        return (-x if p.startswith("guard 4") else x), s, a

    n = Nexus(fragile, identity="b", verify=verify, version="a")
    n.learn([row(10, "protect", "guard")])
    n.learn(lesson())
    panel = [row(i, "test", k) for k in ("copy", "guard") for i in range(40, 44)]
    with pytest.raises(ValueError):
        n.qualify(panel + [row(0, "test")])
    audit = n.qualify(panel)
    assert audit["reasons"] == [["guard", "regression"]]
    audit["passed"] = True
    with pytest.raises(ValueError):
        n.save(tmp_path / "receiver", serving=True)
    with pytest.raises(ValueError):
        n.qualify(panel)


def test_format_pilot_requires_new_pairs_and_renders_course(tmp_path):
    from origami.api import Model

    learner = session()
    learner.learn([row(12, "protect", "keep")])
    learner.learn(lesson() + [row(11, "teach")])
    pilot = [row(i, "pilot") for i in range(70, 74)]
    forms = {"raw": lambda p: p, "cue": lambda p: "cue " + p}

    def gen(p):
        return p.split()[-1] if p.startswith("cue") else None

    chosen = learner.check_format(pilot, formats=forms, generate=gen, min_pairs=3)
    assert chosen["selected"] == "cue" and chosen["reads"] == 16
    with pytest.raises(ValueError):
        learner.check_format(pilot, formats=forms, generate=gen, min_pairs=2)
    (tmp_path / "model").mkdir()
    text = Model.load(tmp_path / "model", directory=tmp_path / "text", backend="hf")
    with pytest.raises(ValueError):
        learner.course(text, test=[row(70, "test")])
    job = learner.course(text, test=[row(80, "test")], render=forms["cue"])
    assert job.spec["protected"][0]["prompt"].startswith("cue")
    assert job.spec["skills"][0]["test"][0]["prompt"] == "cue copy 80 yes"
    assert job.verifiers["copy"]("cue copy 80 yes", "yes")
    assert (
        session().check_format(
            pilot, formats=forms, generate=lambda p: None, min_pairs=1
        )["selected"]
        is None
    )
