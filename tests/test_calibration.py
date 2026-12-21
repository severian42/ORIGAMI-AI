"""No model download or framework needed. The test decoder has a known causal response."""

from copy import deepcopy
from importlib.resources import files
import json
import numpy as np
import pytest

import origami
from origami.portable import Session
from origami.workbench.app import Engine, validate
from origami.workbench.calibrate import SAMPLE, prepare


class Fixture:
    depth, width, context = 8, 3, 128
    fingerprint, device, dtype, kind = "guide", "cpu", "float", "fixture"
    tokens = "start end yes no guard new pass fail Y N other".split()
    fault = ""
    touched = False

    def encode(self, text):
        return [
            self.tokens.index(t.upper() if t in ("y", "n") else t)
            for t in text.lower().split()
        ]

    def decode(self, ids):
        return self.tokens[ids[0]]

    def run(self, ids, depths, edit, steps):
        i = ids[0]
        h = np.eye(3)[int(i == 1)]
        z = np.zeros(len(self.tokens))
        z[9] = 1
        if edit is not None:
            layer, delta = edit
            if layer == 4 and delta[1] > 0 and i in (2, 5, 6):
                z[8] = delta[1] * 8
            if self.fault == "drift" and i == 4:
                z[:6] = -4
            if self.fault == "flip" and i == 4:
                z[8] = 2
            if self.fault == "confirm" and i == 7:
                z[8] = 3
            if self.fault == "repeat":
                z[3] = getattr(self, "count", 0)
                self.count = z[3] + 0.0001
            if self.fault == "failure":
                raise ArithmeticError("probe failure")
            self.touched = True
        elif self.fault == "leak" and self.touched:
            z[1] = 0.001
        if self.fault == "tie":
            z[8] = z[9]
        return {k: np.stack([h, h]) for k in depths}, z, []


def task():
    return dict(
        pairs=[("start", "end")],
        checks=[("yes", " y"), ("no", " n")],
        confirm=[("pass", " y"), ("fail", " n")],
        protected=["guard"],
        choices=(" y", " n"),
        strengths=(0.5, 0.25),
    )


def test_signed_choice_search_and_scope():
    with Session(Fixture()) as m:
        data = task()
        data["pairs"] = [("end", "start")]
        c = m.calibrate(**data)
        assert (c.action, c.layer, c.strength) == ("intervene", 4, -0.25)
        assert len(c.report["trials"]) == 12 and c.report["confirmation"]["fixed"] == 1
        assert c.report["work"] == m.work and m.work["prefills"] == 2 + 3 * 15 + 4 * 3
        json.dumps(c.report, allow_nan=False)
        assert c.predict("new")["answer"] == " n"
        assert c.predict("GUARD", allow_edit=True)["reason"] == "protected"
        assert c.predict("new", allow_edit=True)["answer"] == " y"
        assert c.predict("new", allow_edit=True, min_margin=2)["action"] == "review"
        assert c.predict("new", min_mass=1)["answer"] is None
        assert c.predict("new", allow_edit=True)["restored"]
        with pytest.raises(ValueError):
            c.predict("new", allow_edit=1)
    with pytest.raises(RuntimeError, match="closed"):
        c.predict("new")


def test_unconditional_and_conditional_scores():
    m = Session(Fixture())
    s = m.score_choices("yes", (" y", " n"))
    assert s["margin"] == -1 and s["top"] == "N"
    assert s["candidates"][0]["conditional"] == pytest.approx(1 / (1 + np.e))
    assert s["candidates"][0]["probability"] == pytest.approx(1 / (10 + np.e))
    assert m.work["prefills"] == 1
    m._backend.fault = "tie"
    assert m.score_choices("new", (" y", " n"))["choice"] is None


@pytest.mark.parametrize("fault", ["drift", "flip", "confirm"])
def test_rejected_edits_preserve(fault):
    m = Session(Fixture())
    m._backend.fault = fault
    c = m.calibrate(**task())
    assert c.action == "preserve" and c.layer is None
    assert c.report["restored"] and c.strength == 0
    if fault == "confirm":
        assert c.reason == "confirmation_lost_correct_answer"
        assert c.report["confirmation"]["broken"] == 1
    else:
        assert c.report["confirmation"] is None
        assert all(t["reason"] == "protected_drift" for t in c.report["trials"])
    n = m.work["edits"]
    assert c.predict("new", allow_edit=True)["answer"] == " n"
    assert m.work["edits"] == n


@pytest.mark.parametrize("fault", ["failure", "leak", "repeat"])
def test_unsafe_runtime_is_closed(fault):
    m = Session(Fixture())
    m._backend.fault = fault
    with pytest.raises((RuntimeError, ArithmeticError)):
        m.calibrate(**task())
    with pytest.raises(RuntimeError, match="closed"):
        m.score_choices("new", (" y", " n"))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(protected=["START"]),
        dict(choices=(" y", " Y")),
        dict(strengths=[float("nan")]),
        dict(checks=[("yes", " y"), ("no", " y")]),
        dict(confirm=[("YES", " y"), ("fail", " n")]),
        dict(choices=(" y n", " n"), checks=[("yes", " y n"), ("no", " n")]),
        dict(protected=[]),
        dict(strengths=[0]),
        dict(max_js=True),
    ],
)
def test_invalid_inputs_fail_before_inference(kwargs):
    m = Session(Fixture())
    with pytest.raises(ValueError):
        m.calibrate(**(task() | kwargs))
    assert m.work["prefills"] == 0


def test_discovery_without_weights(tmp_path, monkeypatch):
    root = tmp_path / "models--Team--Small" / "snapshots" / "revision"
    root.mkdir(parents=True)
    (root / "config.json").write_text('{"model_type":"qwen2"}')
    (root / "tokenizer.json").write_text("{}")
    assert origami.discover_models(tmp_path) == []
    (root / "model.safetensors").write_bytes(b"metadata only")
    rows = origami.discover_models(tmp_path)
    assert rows[0]["backends"] == ["hf"] and rows[0]["weight_bytes"] == 13
    monkeypatch.setattr(origami, "discover_models", lambda: rows)
    engine = Engine()
    discovered = engine.discover()
    assert str(root) not in json.dumps(discovered)
    key = next(iter(discovered))
    prompt = dict(model=key, inputs=dict(calibration=SAMPLE))
    with pytest.raises(ValueError):
        validate(prompt, None)
    assert validate(prompt, None, engine.cached)[0] == key
    monkeypatch.undo()
    (root / "adapter_config.json").touch()
    assert not origami.discover_models(tmp_path)
    engine.close()


def test_workbench_guards_and_replays():
    args, probe, texts = prepare(SAMPLE)
    assert len(texts) == 13 and probe.endswith("Answer:")
    assert args["choices"] == (" Yes", " No")
    invalid = deepcopy(SAMPLE)
    invalid["probe"] = invalid["checks"][1][0]
    with pytest.raises(ValueError, match="different"):
        prepare(invalid)
    root = files("origami.workbench")
    edit = json.loads(root.joinpath("calibration.json").read_text())
    keep = json.loads(root.joinpath("preserve.json").read_text())["result"]
    assert edit["report"]["confirmation"]["fixed"] == 1
    assert keep["report"]["confirmation"] is None
    for d in (edit, keep):
        r = d["report"]
        assert len(r["trials"]) == 18
        assert d["work"]["prefills"] == r["work"]["prefills"] + d["decision"]["reads"]
        assert d["decision"]["edited"] == (r["action"] == "intervene")
        if r["action"] == "preserve":
            assert d["decision"]["baseline"] == d["decision"]["scores"]


def test_cutoff_is_fixed_before_confirmation():
    m = Session(Fixture())
    c = m.calibrate(**task())
    d = c.report["diagnostics"]
    assert d["practice"]["constant"] and d["practice"]["correct"] == 1
    assert d["confirmation"]["cutoff_correct"] == 1
    assert d["cutoff"] == 0
    other = task()
    other["confirm"] = [("pass", " n"), ("fail", " y")]
    reject = m.calibrate(**other)
    assert reject.report["diagnostics"]["cutoff"] == d["cutoff"]
    assert reject.action == "preserve"


def test_session_closes_after_bad_prediction_replay():
    m = Session(Fixture())
    c = m.calibrate(**task())
    m._backend.touched = False
    m._backend.fault = "leak"
    with pytest.raises(RuntimeError, match="Restore"):
        c.predict("new", allow_edit=True)
    with pytest.raises(RuntimeError, match="closed"):
        c.predict("new")


def test_workbench_discovery_uses_server_paths_and_cleans_up(monkeypatch):
    from types import SimpleNamespace

    calls = []
    row = dict(
        name="Example",
        path="/trusted/snapshot",
        backends=["hf"],
        installed=["hf"],
        weight_bytes=3,
    )
    monkeypatch.setattr(origami, "discover_models", lambda: [row])

    def load(path, **kw):
        calls.append((path, kw))
        return SimpleNamespace(
            close=lambda: calls.append("released"), session=Session(Fixture())
        )

    monkeypatch.setattr(origami, "autonomous", load)
    engine = Engine()
    key = next(iter(engine.discover()))
    monkeypatch.setattr("origami.workbench.app.run", lambda bot, args: {"ok": True})
    assert engine.execute(dict(model=key, inputs=dict(calibration=SAMPLE)))["ok"]
    engine.close()
    assert calls == [
        ("/trusted/snapshot", dict(download=False, backend="hf")),
        "released",
    ]
    with pytest.raises(ValueError):
        engine.execute(
            dict(model="/untrusted/snapshot", inputs=dict(calibration=SAMPLE))
        )


def test_serving_limits_reject_an_unusable_fix_and_are_inherited():
    with Session(Fixture()) as m:
        g = m.calibrate(**task(), min_margin=3)
        assert g.reason == "no_eligible_trial"
        assert not g.report["confirmation"]
        assert any(
            t["reason"] == "no_served_gain" and t["fixed"] for t in g.report["trials"]
        )
        assert g.predict("new", allow_edit=True)["action"] == "review"
        assert g.predict("new", min_margin=0)["answer"] == " n"


def test_batch_is_frozen_and_no_extra_reads_for_comparators():
    with Session(Fixture()) as m:
        g = m.calibrate(**task())
        g.report["diagnostics"]["cutoff"] = 100
        before = m.work
        for rows in (
            [],
            [("yes", " y")],
            [("new", " y"), ("NEW", " n")],
            [("new", " y"), ("PASS", " y")],
            [("guard", " n")],
            [("start", " y")],
            [("new", "x")],
            [("new", " y")] * 65,
        ):
            with pytest.raises(ValueError):
                g.evaluate(rows, allow_edit=True)
        assert m.work == before
        rows = [("new", " y"), ("other", " n")]
        x = g.evaluate(rows, allow_edit=True)
        assert x["cutoff"] == 0
        assert x["work"]["prefills"] == 8
        assert x["original"]["correct"] == x["threshold"]["correct"] == 1
        assert x["guided"]["correct"] == 2 and x["gained"] == 1 and x["lost"] == 0
        assert g.evaluate(rows)["work"]["prefills"] == 2
        assert x["constant"] == dict(original=True, threshold=True, guided=False)
        assert x["by_label"][0]["original"]["wrong"] == 1
        assert x["by_label"][0]["guided"]["correct"] == 1
        assert x["by_label"][1]["guided"]["correct"] == 1
        json.dumps(x, allow_nan=False)


def test_approval_checks_delivery_again_at_confirmation():
    class Fragile(Fixture):
        def run(self, ids, depths, edit, steps):
            h, z, tokens = super().run(ids, depths, edit, steps)
            if ids[0] == 7 and edit is not None:
                z[8] = 0.96
            return h, z, tokens

    with Session(Fragile()) as m:
        guide = m.calibrate(**task(), min_margin=0.2)
        panel = guide.report["confirmation"]
        assert panel["correct"] == 2
        assert panel["serving"]["lost_to_review"] == 1
        assert guide.reason == "confirmation_lost_served_answer"
        assert guide.action == "preserve" and guide.report["repeatable"]


def test_ties_are_separate_from_corrections_and_new_errors():
    class Tie(Fixture):
        def run(self, ids, depths, edit, steps):
            h, z, tokens = super().run(ids, depths, edit, steps)
            if ids[0] in (2, 6) and edit is None:
                z[8] = 1
            if ids[0] == 7:
                z[8] = 1 if edit is None else 2
            return h, z, tokens

    with Session(Tie()) as m:
        g = m.calibrate(**task())
        c = g.report["confirmation"]
        assert c["ties_resolved"] == 1 and c["mistakes_corrected"] == 0
        assert c["serving"]["new_errors"] == 1
        assert g.reason == "confirmation_new_served_error"


def test_workbench_batch_scored_after_search_and_multiline_guard():
    from origami.workbench.calibrate import run_calibration

    spec = dict(
        **task(), template="{text}", probe="new", max_js=0.02, min_mass=0, min_margin=0
    )
    for k in ("pairs", "checks", "confirm"):
        spec[k] = [list(row) for row in spec[k]]
    spec["strengths"] = list(spec["strengths"])
    spec["protected"] = ["guard\nother"]
    with Session(Fixture()) as m:
        no_batch = run_calibration(m, spec)
        result = run_calibration(m, spec | dict(batch=[["other", " n"]]))
        assert no_batch["report"] == result["report"]
        assert result["batch"]["guided"]["correct"] == 1
        assert result["batch"]["work"]["prefills"] == 4
        assert prepare(spec)[0]["protected"] == ["guard\nother"]
        before = m.work
        with pytest.raises(ValueError, match="Batch case 1"):
            run_calibration(m, spec | dict(batch=[["new", " n"]]))
        with pytest.raises(ValueError, match="overlap"):
            run_calibration(m, spec | dict(batch=[["NEW", " n"]]))
        assert m.work == before


def test_resolve_checkpoint_is_local_and_backend_specific(monkeypatch):
    from origami.portable import discovery

    for backends, result in [
        (dict(hf=True, mlx=True), "hf"),
        (dict(hf=False, mlx=True), "mlx"),
    ]:
        assert discovery.alias_backend("smollm2", backends) == result
        assert discovery.alias_backend("qwen3", backends) == "hf"
    row = dict(path="/local/model", backends=["mlx"], installed=["mlx"])
    monkeypatch.setattr(discovery, "discover_models", lambda: [row])
    key = discovery.checkpoint_key(row["path"], "mlx")
    assert origami.resolve_checkpoint(key, backend="mlx") == row["path"]
    with pytest.raises(FileNotFoundError):
        origami.resolve_checkpoint(key, backend="hf")
    with pytest.raises(FileNotFoundError):
        origami.resolve_checkpoint(row["path"], backend="mlx")
    row["installed"] = []
    with pytest.raises(ImportError):
        origami.resolve_checkpoint(key, backend="mlx")
