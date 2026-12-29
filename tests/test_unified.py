"""Public workflows. Only backend-specific checks need local model libraries."""

from contextlib import contextmanager
import numpy as np
import pytest

from origami.api import Geometry, Model, Verify
from origami.unified import diagnosis
from origami.unified.visual import shape


def test_api():
    import origami
    from origami import api

    assert set(api.__all__) == {
        "Nexus",
        "Investigator",
        "CodingEngineer",
        "TaskSession",
        "Draft",
        "Model",
        "Evolve",
        "Geometry",
        "Verify",
        "Memory",
        "Workbench",
    }
    for name in api.__all__:
        assert getattr(origami, name) is getattr(api, name)
    assert callable(origami.geometry) and callable(origami.xray)


def test_paired_geometry():
    x = np.array([[1, 0], [-1, 0], [1, 1], [-1, 1]], float)
    g = Geometry(x, "m")
    x[:] = 0
    np.testing.assert_allclose(g.differences, [[-2, 0], [-2, 0]])
    assert g.agreement() == [1, 1]
    assert g.reconstruct(["x", "y"] * 2, Geometry([[-2, -1], [2, 1]], "m")) == [
        "y",
        "x",
    ]
    assert Geometry(x, "m").agreement() == [None, None]
    with pytest.raises(ValueError):
        g.states[0, 0] = 5
    with pytest.raises(ValueError):
        g.reconstruct(["x", "y"] * 2, Geometry(x, "m", "other"))
    with pytest.raises(ValueError):
        Geometry([[1]], "m").agreement()
    with pytest.raises(ValueError):
        Geometry([[float("nan")]], "m")


def test_verification():
    assert Verify("number").accepts("", "2", "2.0")
    assert not Verify().accepts("", "", " ")
    with pytest.raises(ValueError):
        Verify(check=lambda *_: True)
    with pytest.raises(ValueError):
        Verify("exact", lambda *_: 1, "a").accepts("", "", "ok")
    assert shape('<rect width="5" height="3"/>') == shape(
        "<rect height='3' width='5' />"
    )
    for value in (
        '<circle r="1" r="2"/>',
        '<circle r="0"/>',
        '<circle r="3" href="x"/>',
        "<script/>",
        '<rect width="1"/>',
    ):
        with pytest.raises(ValueError):
            shape(value)


def test_course_binding(tmp_path):
    from test_learning_runtime import course_items

    base = tmp_path / "base"
    base.mkdir()
    with pytest.raises(ValueError):
        Model.load(base, directory=base / "run")
    m = Model.load(base, directory=tmp_path / "run")
    assert m.memory.active == {}
    data = list(course_items())
    old = data.pop(0)["cases"]
    assert m.protect(color=old) is m
    with pytest.raises(ValueError):
        m.protect(color=old)
    with pytest.raises(ValueError):
        m.protect(bad=old[:1])
    with pytest.raises(ValueError):
        m.course(course_items())
    with pytest.raises(ValueError):
        m.course(data, verifier={"wrong": "exact"})
    with pytest.raises(ValueError):
        m.course(data, rounds=3, settings={"rounds": 2})
    j = m.course(data, verifier=Verify(), rounds=2)
    assert m.course(j) is j
    assert j.spec["settings"]["rounds"] == 2
    with pytest.raises(ValueError):
        m.course(j, rounds=1)
    assert not (tmp_path / "run").exists()


def test_diagnosis():
    delta = diagnosis._fit([[2, 0], [0, 1]], 1, 9, 0.01)
    assert delta[0] < -4 and delta[1] == 0
    d = diagnosis.DiagnosisReport(
        "base",
        None,
        "hf",
        None,
        "red",
        "blue",
        1,
        8,
        frozenset(),
        (
            ("sum", "red prompt", "1", "1", "red", "1", "red"),
            ("sum", "another", "2", "2", "red", "2", "2"),
        ),
    )
    assert d.summary()["sum"] == dict(
        n=2, before=2, after=0, lost=2, fixed=0, recovered=2, placebo=1, specific=1
    )
    with pytest.raises(ValueError):
        diagnosis.repair(None, d, reduce_on=[], preserve_on=[])


@pytest.mark.parametrize("harm", [False, True])
def test_one_shot_repair(monkeypatch, tmp_path, harm):
    @contextmanager
    def bound(*args):
        yield [False], 1

    @contextmanager
    def apply(net, *args):
        net[0] = True
        try:
            yield
        finally:
            net[0] = False

    def generate(net, q):
        if q == "sum":
            return "4" if net[0] else "K"
        return "K" if not net[0] or not harm else "4"

    monkeypatch.setattr(diagnosis, "_bound", bound)
    monkeypatch.setattr(diagnosis, "_apply", apply)
    monkeypatch.setattr(diagnosis, "_generate", generate)
    monkeypatch.setattr(diagnosis, "_keys", lambda net, texts: set(texts))
    r = diagnosis.Repair(None, {}, np.zeros(1), {"seen"})
    path = tmp_path / "patch.json"
    old = {"copy": [dict(prompt="copy", answer="K")]}
    with pytest.raises(ValueError):
        r.verify(target={"a": [dict(prompt="seen", answer="4")]}, protected=old)
    with pytest.raises(ValueError):
        r.save_verified(path)
    args = dict(target={"a": [dict(prompt="sum", answer="4")]}, protected=old)
    assert r.verify(**args)["passed"] == (not harm)
    with pytest.raises(RuntimeError):
        r.verify(**args)
    if harm:
        with pytest.raises(ValueError):
            r.serve()
        return
    digest = r.save_verified(path)
    with diagnosis.open_repair(None, path, sha256=digest) as ask:
        assert ask("sum") == "4"
    with pytest.raises(RuntimeError):
        ask("sum")
    path.write_text("{}")
    with pytest.raises(ValueError):
        diagnosis.open_repair(None, path, sha256=digest)
    r._delta[0] = 3
    with pytest.raises(ValueError):
        r.serve()


def test_tiny_hf(tmp_path):
    torch = pytest.importorskip("torch")
    from test_generative import tiny

    model = Model.load(tiny(tmp_path), backend="hf", directory=tmp_path / "learner")
    g = model.measure(["red", "blue", "1 red", "1 blue"])
    assert g.states.shape == (4, 32)
    d = model.diagnose(
        reference=model,
        tasks={"check": [dict(prompt="red answer", answer="red")]},
        token="red",
        placebo="blue",
        tokens=4,
    )
    assert not d.summary()["check"]["lost"]
    with diagnosis.decoder(model, tokens=4) as (net, _):
        w = diagnosis._head(net).weight
        saved = w.detach().clone()
        with pytest.raises(RuntimeError):
            with diagnosis._apply(net, 2, np.ones(32, np.float32)):
                assert not torch.equal(w, saved)
                raise RuntimeError("rollback")
        assert torch.equal(w, saved)


def test_protected_effects(tmp_path):
    from origami.evolve.runtime.reporting import protection

    e = dict(
        protected=["1", "2", "3"],
        forced=["1", "3", "0"],
        qualification=dict(protected_flags=[True, True, False]),
        forced_loss=1,
    )
    assert protection(
        e,
        [dict(group="protect-old-0"), dict(group="protect-old-0"), dict(group="copy")],
    ) == dict(
        old=dict(total=2, baseline=2, lost=1), copy=dict(total=1, baseline=0, lost=0)
    )
    with pytest.raises(ValueError):
        protection(e, [])
    path = tmp_path / "link"
    path.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        Model.load(tmp_path, directory=path)


def test_subset_binding(monkeypatch, tmp_path):
    from origami.unified import Run
    from origami.evolve.runtime import bundle
    from types import SimpleNamespace

    active = {"new": "v1"}
    runtime = SimpleNamespace(
        root=tmp_path,
        report=lambda: {"active": active},
        recheck=lambda course: {"new": {}},
    )
    (tmp_path / "runtime.json").write_text("{}")
    j = SimpleNamespace(
        spec=dict(skills=[dict(name="new"), dict(name="absent")]),
        fingerprint="v1",
        versions={},
    )
    result = Run(runtime, j)
    with pytest.raises(ValueError):
        result.save_verified("unused")
    monkeypatch.setattr(bundle, "export", lambda root, destination, **kwargs: kwargs)
    assert result.save_verified("unused", required=["new"]) == dict(
        required=("new",), expected={"new": "v1"}, subset=True
    )
    active["new"] = "v2"
    with pytest.raises(ValueError):
        result.save_verified("unused", required=["new"])


def test_workshop_and_artifacts(tmp_path):
    m = Model.load(tmp_path, directory=tmp_path.parent / "other")
    course, panel = m.workshop()
    assert course.settings["weight_gb"] == 10 and len(panel["cases"]) == 16
    rows = [
        dict(
            id="a",
            role="target",
            skill="circle",
            expected='<circle r="3"/>',
            before='<circle r="2"/>',
            after='<circle r="3"/>',
        ),
        dict(
            id="b",
            role="protected",
            skill="circle",
            expected='<circle r="6"/>',
            before='<circle r="6"/>',
            after='<circle r="6"/>',
        ),
    ]

    def check(a, b):
        return shape(a) == shape(b)

    assert Verify.artifacts(rows, check=check)["passed"]
    rows[1]["after"] = rows[0]["after"]
    assert not Verify.artifacts(rows, check=check)["passed"]
    with pytest.raises(ValueError):
        Verify.artifacts(rows[:1], check=check)
    with pytest.raises(ValueError):
        Verify.artifacts(rows * 2, check=check)
    with pytest.raises(ValueError):
        Verify.artifacts(rows, check=lambda a, b: 1)


def test_token_panel_preserves_leading_space(monkeypatch):
    from types import SimpleNamespace

    key = dict(prompt="what now", answer=" K")
    assert diagnosis._tasks({"intent": [key]}, token_tasks=["intent"])[0][-1] == " K"
    assert diagnosis._tasks({"intent": [key]})[0][-1] == "K"
    tok = SimpleNamespace(
        encode=lambda *a, **kw: [1], decode=lambda ids: " K", eos_token_id=0
    )
    net = SimpleNamespace(tok=tok)
    monkeypatch.setattr(diagnosis, "_forward", lambda *a: 1)
    assert diagnosis._read(net, "hello", "token") == " K"
    with pytest.raises(ValueError):
        diagnosis._read(net, "hello", "guess")
    r = diagnosis.Repair(None, {}, np.zeros(1), set())
    with pytest.raises(ValueError):
        r.verify(
            target={"sum": [key]}, protected={"intent": [key]}, token_tasks=["sum"]
        )


def test_declared_dependency_closure(tmp_path, monkeypatch):
    from origami.evolve.runtime import bundle

    state = {"active": {"print": "p", "courier": "c"}}
    entries = {"c": {"skill": "courier", "approved": True, "depends": {"print": "p"}}}
    monkeypatch.setattr(bundle.ledger, "load", lambda root: (state, entries))
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="Dependent"):
        bundle.export(tmp_path, dest, required=["courier"], subset=True)
    with pytest.raises(ValueError, match="changed"):
        bundle.export(tmp_path, dest, expected={"print": "p"})
    assert not dest.exists()
