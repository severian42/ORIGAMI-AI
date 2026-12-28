"""Consolidation mechanics, failure decisions and optional real decoder smoke test."""

from contextlib import contextmanager
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from origami.unified import shared
from origami.unified.balance import priorities
from origami.unified.qualification import schedule, verify_decisions


def test_margins_bias_and_controls():
    ce = [0.1, 0.5, 0.1, 0.5]
    gaps = [5, 5, 11, -1]
    r = priorities(ce, ce, gaps, "relational")
    assert r["contrast"] == [5, 5] and r["bias"] == [0, 6] and r["weak"] == [5, -1]
    assert r["weight"][0] < 1 < r["weight"][1]
    assert sum(r["weight"]) == pytest.approx(2)
    assert priorities(ce, ce, [5, 5, -1, 11], "relational")["weight"] == r["weight"]
    assert priorities(ce, ce, gaps, "shuffled")["weight"] == r["weight"][::-1]
    for k in ("balanced", "loss", "worst"):
        assert priorities(ce, ce, gaps, k)["weight"] == [1.0, 1.0]
    for broken in ([0.0, 1.0, 2.0], [-1.0, 1.0, 1.0, 1.0], [0.0, 1.0, np.nan, 1.0]):
        with pytest.raises(ValueError):
            priorities(broken, ce, gaps, "balanced")
    for batches in schedule({"one": 1, "two": 3}, 2, 811):
        assert len(batches) == 3
        assert sorted(dict(b)["two"] for b in batches) == list(range(3))
        assert all(dict(b)["one"] == 0 for b in batches)


def test_fail_closed():
    one = shared._report([True, False], [False, True])
    improved = shared._report([False, False], [True, True])
    reasons = shared._reasons(
        {"old"}, {"old": improved}, {"old": one}, {"control": one}, 0.5
    )
    assert reasons == ["old: lost routed answers", "control: protection"]
    reasons = shared._reasons({"old"}, {"old": one}, {}, {}, 0.5)
    assert set(reasons) == {
        "old: lost prior answers",
        "old: pair floor",
        "no complete pair gained",
    }
    for opts in (
        dict(replay_pairs=True),
        dict(initialization="all"),
        dict(min_pairs=0),
        dict(lr=float("nan")),
    ):
        with pytest.raises(ValueError):
            shared.consolidate(None, {}, {}, audit={}, protected={}, **opts)


def pair(prefix):
    return [
        dict(prompt=prefix + " " + answer, answer=answer) for answer in ("red", "blue")
    ]


def test_archive_only_complete_verified_attempts():
    pool = [dict(x, group="one") for x in pair("practice")]
    run = Obj(course=Obj(spec=dict(skills=[dict(name="old", practice=pool)])))
    step = dict(
        new=[[0, "red"]], review=dict(final_pass=[True, True], attempts=["red", "blue"])
    )
    event = dict(skill="old", approved=True, training=dict(rounds=[step]))
    args = run, {"old": "revision"}, {"revision": event}, 1, {"old": shared._exact}
    assert shared._archive(*args) == {}
    step["new"].append([1, "blue"])
    assert shared._archive(*args) == {"old": pair("practice")}
    step["review"]["final_pass"][1] = False
    with pytest.raises(ValueError, match="Unverified"):
        shared._archive(*args)


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, **opts):
        return list(map(ord, text.casefold().replace("!", "")))


class Fold:
    state = 0

    def snapshot(self):
        return self.state

    def restore(self, state):
        self.state = state

    def identifier(self):
        return str(self.state)

    def relative(self):
        return self.state / 100

    def export(self, path, *, audit_digest):
        path.write_text(self.identifier() + " " + audit_digest)

    def load(self, path, *, audit_digest):
        v, h = path.read_text().split()
        assert h == audit_digest
        self.state = int(v)
        return v


@pytest.fixture
def course(tmp_path, monkeypatch):
    # This deliberately tiny receiver answers only red before a warm update.
    net = Obj(
        fold=Fold(),
        tok=Tokenizer(),
        cfg=Obj(max_length=128, tokens=10, stop="eos"),
        profile="tiny",
        backend="hf",
        work={"updates": 0},
        _optimizer=lambda: None,
        _prompts=lambda text, seen: None,
    )
    active = {"old": "rev"}
    cfg = dict(base="tiny", settings=dict(max_norm=0.2), backend="hf")
    state = dict(active=active, binding=cfg)
    event = dict(run="v1", skill="old", method="native", seen=[])
    run = Obj(
        _active=active.copy(),
        _binding="v1",
        runtime=Obj(root=tmp_path, model="tiny", backend="hf"),
        verify=lambda: None,
        course=Obj(spec=dict(skills=[], protected=[])),
    )

    @contextmanager
    def opening(*args):
        net.fold.restore(0)
        yield net

    def predict(net, prompts, original=False):
        return [
            q.split()[-1] if (net.fold.state >= 2 and not original) else "red"
            for q in prompts
        ]

    def update(net, rows, policy, opt, lr):
        net.work["updates"] += 1
        net.fold.state += 1
        return dict(loss=1.0, **priorities([1.0] * 4, [1.0] * 4, [2.0] * 4, policy))

    monkeypatch.setattr(shared, "_open", opening)
    monkeypatch.setattr(shared, "generate", predict)
    monkeypatch.setattr(shared, "update", update)
    monkeypatch.setattr(shared.ledger, "load", lambda root: (state, {"rev": event}))
    monkeypatch.setattr(
        shared.ledger, "mount", lambda root, net, ev: net.fold.restore(1)
    )
    monkeypatch.setattr(
        shared.ledger, "predict", lambda root, net, ev, q: predict(net, q)
    )
    return run, net


def panels(prefix=""):
    return dict(
        **{
            split: {k: pair(prefix + split + k) for k in ("old", "new")}
            for split in ("teach", "development", "audit")
        },
        protected={"guard": [dict(prompt=prefix + "copy red", answer="red")]},
    )


def test_overlap_and_checker(course):
    run, net = course
    data = panels()
    data["audit"]["old"][1]["prompt"] = data["teach"]["new"][0]["prompt"] + "!"
    with pytest.raises(ValueError, match="overlapping"):
        shared.consolidate(run, **data)
    with pytest.raises(ValueError, match="distinguish"):
        shared.consolidate(
            run, **panels(), checkers={"old": lambda a, b: True}, version="v2"
        )
    with pytest.raises(ValueError, match="budget"):
        shared.consolidate(
            run, **panels(), initialization="adaptive", epochs=1, max_updates=1
        )
    with pytest.raises(ValueError, match="external"):
        shared.consolidate(run, **panels(), observe={"old": ["copy red"], "new": ["b"]})
    run.course.spec["protected"] = [
        dict(group="protect-legacy-3", prompt="earlier", answer="x")
    ]
    with pytest.raises(ValueError, match="registered protection"):
        shared.consolidate(run, **panels())
    assert net.work["updates"] == 0


def test_failure_never_exported(course, tmp_path):
    run, net = course
    branch = shared.consolidate(run, **panels(), initialization="fresh", epochs=1)
    assert not branch.passed and branch.report["reasons"] and net.fold.state == 1
    assert not verify_decisions(branch.report, **panels(), sha256=branch.sha256)
    with pytest.raises(ValueError, match="Blocked"):
        branch.save_verified(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_adaptive_serving_and_lineage(course, tmp_path):
    run, net = course
    result = shared.consolidate(
        run,
        **panels(),
        epochs=1,
        initialization="adaptive",
        max_updates=2,
        observe={"old": ["observe red"], "new": ["observe blue"]},
    )
    r = result.report
    assert (
        result.passed
        and r["selected_start"] == "inherit"
        and r["total_work"]["updates"] == 2
    )
    assert r["counterfactual"]["fresh"]["new"] == ["red"]
    assert r["observation"]["new"] == ["blue"] and net.fold.state == 1
    assert verify_decisions(r, **panels(), sha256=result.sha256)
    html = result.write_report(tmp_path / "decision.html").read_text()
    assert "Qualified for this panel" in html and "observe blue" not in html
    assert "<script" not in html
    target = tmp_path / "good"
    sha = result.save_verified(target)
    with pytest.raises(ValueError, match="manifest"):
        shared._manifest(target, "0" * 64)
    with shared.open_shared(Obj(backend="hf", path="tiny"), target, sha256=sha) as ask:
        assert ask(["never seen blue"]) == ["blue"]
    with pytest.raises(RuntimeError, match="Closed"):
        ask(["t red"])
    with pytest.raises(ValueError, match="overlapping"):
        shared.consolidate(run, **panels(), parent=(target, sha))
    shifted = panels("later")
    shifted["protected"] = {"different": shifted["protected"]["guard"]}
    with pytest.raises(ValueError, match="Parent"):
        shared.consolidate(run, **shifted, parent=(target, sha))
    stale = panels("new")
    stale["teach"]["old"] = panels()["teach"]["old"]
    stale["teach"]["old"][0]["answer"] = "green"
    with pytest.raises(ValueError, match="Conflicting"):
        shared.consolidate(run, **stale, parent=(target, sha))
    reuse = panels("next")
    reuse["teach"]["old"] = panels()["teach"]["old"]
    child = shared.consolidate(run, **reuse, epochs=1, parent=(target, sha))
    assert child.report["lineage"] == [sha] and not child.passed
    r["trace"]["rounds"][0]["steps"][0]["weight"][0] = 0
    with pytest.raises(ValueError, match="digest"):
        verify_decisions(r, **panels(), sha256=result.sha256)
    with pytest.raises(ValueError, match="weight"):
        verify_decisions(r, **panels(), sha256=shared._key(r))
    assert not result.passed
    with pytest.raises(ValueError, match="changed"):
        result.save_verified(tmp_path / "altered")
    (target / "shared.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="weights"):
        shared._manifest(target, sha)


def test_real_torch_training_and_rollback(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_generative import tiny
    from origami.evolve.job import DEFAULTS, _open
    from origami.unified.balance import update
    from origami.api import Model

    m = Model.load(tiny(tmp_path), directory=tmp_path / "r", backend="hf")
    with _open(
        str(m.path), "hf", dict(DEFAULTS, rank=1, depth=1, tokens=4, stop="eos")
    ) as net:
        net._runtime_single = True
        data = {
            k: [
                dict(prompt=f"answer {j}", answer="answer " + c)
                for j, c in zip((i, i + 1), ("red", "blue"))
            ]
            for k, i in (("old", 0), ("new", 2))
        }
        bank = shared._panel(net, data, set())
        rows = bank["old"] + bank["new"]
        base = net.fold.snapshot()
        identifier = net.fold.identifier()
        for k in shared.POLICIES:
            net.fold.restore(base)
            stats = update(net, rows, k, net._optimizer(), 0.001)
            assert net.fold.identifier() != identifier and stats["loss"] > 0
        net.fold.restore(base)
        with pytest.raises(ValueError, match="norm"):
            shared._fit(
                net,
                bank,
                data,
                dict.fromkeys(data, shared._exact),
                "adaptive",
                base,
                lambda: None,
                policy="relational",
                lr=0.001,
                seed=123,
                epochs=1,
                norm_cap=0.0,
            )
        assert net.fold.identifier() == identifier


def test_transfer_cannot_rescue_or_hide_a_lost_answer(course, tmp_path):
    run, net = course
    panel = {k: pair("seen " + k) + pair("reordered " + k) for k in ("old", "new")}
    success = shared.consolidate(run, **panels(), epochs=1, transfer=panel)
    assert success.passed
    assert verify_decisions(
        success.report, **panels(), sha256=success.sha256, transfer=panel
    )
    assert (
        "Did it transfer?"
        in success.write_report(tmp_path / "transfer.html").read_text()
    )
    with pytest.raises(ValueError, match="presence"):
        verify_decisions(success.report, **panels(), sha256=success.sha256)
    # The example receiver copies the last word. Reverse a cue in just one paraphrase.
    panel["old"][2]["prompt"] = "voice changed blue"
    blocked = shared.consolidate(run, **panels(), epochs=1, transfer=panel)
    assert not blocked.passed and blocked.report["reasons"] == [
        "old: lost transfer answers"
    ]
    assert not verify_decisions(
        blocked.report, **panels(), sha256=blocked.sha256, transfer=panel
    )
    assert net.fold.state == 1
    panel["new"][2:] = reversed(panel["new"][2:])
    with pytest.raises(ValueError, match="Align"):
        shared.consolidate(run, **panels(), epochs=1, transfer=panel)


def test_memory_only_export_and_integrity(course, tmp_path, monkeypatch):
    from origami.unified import Run, Homeostasis
    from origami.unified import sequence_memory as mem
    from origami.evolve.engram_memory import View, cues
    from origami.evolve.job import _key
    from functools import partial

    run, net = course
    root = tmp_path / "parent"
    parent = shared.consolidate(run, **panels(), epochs=1)
    pin = (root, parent.save_verified(root))
    run.homeostasis = partial(Run.homeostasis, run)

    def view(n, texts, check):
        check()
        tokens = [s.split()[-1] for s in texts]
        features = np.eye(4)[[["red", "blue", "up", "down"].index(s) for s in tokens]]
        return View(
            features,
            features,
            tuple(cues(s, list(s)) for s in tokens),
            tuple(tuple(s) for s in tokens),
        )

    def predict(n, texts, original=False):
        return [
            q.split()[-1] if q.split()[-1] in {"red", "blue"} else "up" for q in texts
        ]

    monkeypatch.setattr(mem, "_view", view)
    monkeypatch.setattr(mem, "_open", shared._open)
    monkeypatch.setattr(mem, "generate", predict)
    monkeypatch.setattr(shared, "generate", predict)

    def group(i):
        return {
            k: [
                dict(prompt=f"private {i} {k} {j} {a}", answer=a)
                for j in range(2)
                for a in (("up", "down") if k == "lift" else ("red", "blue"))
            ]
            for k in ("old", "new", "lift")
        }

    data = dict(
        teach=group(1),
        development=group(2),
        audit=group(3),
        transfer=group(4),
        protected={"guard": [dict(prompt="protected red", answer="red")]},
    )
    for name in ("memory", "auto"):
        if name == "memory":
            res = Run.remember(run, **data, parent=pin)
        else:
            res = run.homeostasis(
                **data, parent=pin, config=Homeostasis(mode="engram"), strategy="auto"
            )
        assert res.action == "memory" and res.memory_passed and not res.passed
        assert res.report["total_work"]["updates"] == 0 and net.fold.identifier() == "2"
        with pytest.raises(ValueError):
            res.save_verified(tmp_path / "no")
        assert not verify_decisions(res.report, **data, sha256=res.sha256)
        f = tmp_path / (name + ".json")
        sha = res.save_engram(f)
        model = Obj(backend="hf", path="tiny")
        with mem.open_engram(model, f, sha256=sha, parent=pin) as ask:
            assert ask(["external down", "external blue"]) == ["down", "blue"]
        with pytest.raises(RuntimeError, match="Closed"):
            ask(["repeat down"])
        with pytest.raises(ValueError, match="Changed"):
            with mem.open_engram(model, f, sha256="0" * 64, parent=pin):
                pass
        page = res.write_report(tmp_path / (name + ".html")).read_text()
        assert "private 1" not in page and "<script" not in page
        res.report["homeostasis"]["memory"]["threshold"] = None
        assert not res.memory_passed and res.action == "preserve"
        with pytest.raises(ValueError, match="calibration|action|event trace"):
            verify_decisions(res.report, **data, sha256=_key(res.report))
