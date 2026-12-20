import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from origami import Origami, Compiler, Inference, Train
from origami.studio.cli import main, DEMO
from origami.studio.data import read
from origami.studio import training
from origami.studio.storage import verified
from origami.integrated.runtime import digest

here = Path(__file__).parents[1] / "examples" / "v04"


def example(**kw):
    return {**DEMO, "answer": "coin", **kw}


class Reader:
    adapter = None
    max_length = 256
    kind = "lfm3"
    fingerprint = "a" * 64
    calls = 0
    target = 0
    text = " white "

    def scores(self, strings):
        self.calls += 1
        return np.eye(8)[[self.target]], None, None

    def encode(self, text):
        return [0] * 20

    def complete(self, prompt, max_tokens):
        self.calls += 1
        return dict(text=self.text, generated=1)

    def detach(self):
        self.adapter = None


def configured():
    a = Origami("lfm")
    e = Reader()
    a._receiver = SimpleNamespace(engine=e)
    return a, e


def test_exports_and_lazy_execution():
    a = Origami("smol")
    assert (
        isinstance(a.compiler, Compiler)
        and isinstance(a.train, Train)
        and isinstance(a.inference, Inference)
    )
    x = a.ask(**DEMO, route="hybrid", explain=True)
    assert x["calls"] == 0 and x["diagnostics"]["trace"] and x["answer"] == "coin"
    assert a.ask("Hello", max_calls=0)["status"] == "call_budget"
    assert a.describe()["loaded"] is False
    assert Origami().ask("Hello")["status"] == "policy_abstained"
    assert Origami().ask("Hello", route="direct")["status"] == "no_model"


def test_ambiguity_and_unsupported_wording():
    a = Origami()
    assert (
        a.ask(
            "June has the coin. June has the key. What does June hold now?",
            ["coin", "key"],
        )["answer"]
        is None
    )
    r = json.loads((here / "request.json").read_text())
    assert a.ask(**r)["status"] == "new_wording"
    b, e = configured()
    assert b.ask(**r, route="hybrid")["route"] == "direct" and e.calls == 1
    assert b.ask(**r, route="lookup")["answer"] is None and e.calls == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"choices": "ab"},
        {"prompt": "<|im_start|>"},
        {"choices": ["ab", "AB"]},
        {"choices": [" key", "coin"]},
        {"documents": [1]},
        {"max_calls": True},
        {"max_calls": 2},
        {"max_tokens": 0},
        {"token_budget": 0},
        {"route": "graph"},
        {"route": "compiler", "documents": ["text"]},
    ],
)
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        Origami().ask(**{**DEMO, **bad})


def test_call_budget_veto_and_cost():
    a, e = configured()
    assert a.ask("hi", max_tokens=4, token_budget=23)["calls"] == 0
    assert a.ask(**DEMO, route="direct", token_budget=19)["calls"] == e.calls == 0
    assert a.ask(**DEMO, route="verify")["status"] == "reader_disagrees"
    assert e.calls == 1
    e.target = 1
    assert a.ask(**DEMO, route="verify")["answer"] == "coin"
    z = a.ask("hi", max_tokens=4, token_budget=24)
    assert (
        z["answer"] == "white"
        and z["generated_tokens"] == 1
        and z["prompt_tokens"] == 20
    )
    e.text = " "
    z = a.ask("hi", max_tokens=3)
    assert z["status"] == "empty_generation" and z["calls"] == 1 and e.calls == 4


def test_splits_and_controls(tmp_path):
    a = Origami()
    with pytest.raises(ValueError, match="calibration groups"):
        a.calibrate(example())
    b = a.calibrate(here / "pilot.jsonl")
    assert b.plan and a.plan == {}
    assert b.ask(**DEMO)["status"] == "policy_abstained"
    for row in [
        example(group="pilot-0"),
        json.loads((here / "pilot.jsonl").read_text().splitlines()[0]),
    ]:
        with pytest.raises(ValueError, match="Overlapping"):
            b.evaluate(row)
    report = b.evaluate(here / "check.jsonl")["tasks"]["story/choice/handoffs"]
    assert report["changed_pairs"] == 4 and report["preserved_pairs"] == 4
    assert report["answered"] == 8 and report["complete"] == 0
    b.compiler.threshold = 0.98
    with pytest.raises(ValueError, match="changed"):
        b.ask(**DEMO)
    with pytest.raises(ValueError, match="changed"):
        b.save(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_guard_against_relabeling():
    with pytest.raises(ValueError, match="Conflicting"):
        read([example(), example(answer=0)])
    with pytest.raises(ValueError, match="Duplicate"):
        read([example(id=5), example(id="5")])
    with pytest.raises(ValueError, match="Unreachable"):
        Origami().train.compiler(
            example(prompt="June has the key. What does June hold now?")
        )
    with pytest.raises(ValueError, match="two examples"):
        Origami().train.compiler(example(), update=True)


def test_protected_differences_and_zero_error():
    a = Origami()
    b = a.calibrate(example(answer=0, group="pilot"), min_groups=1)
    assert b.plan["story/choice/default"]["route"] == "abstain"
    rows = example(prompt=DEMO["prompt"].replace("June", "Grace"))
    comparison = b.compare(a, rows, protect=["default"])
    assert comparison["protected_damage"] == comparison["lost"] == ["0"]
    assert not comparison["new_errors"]
    assert a.compare(b, {**rows, "answer": 0}, protect=["default"])["new_errors"] == [
        "0"
    ]
    with pytest.raises(ValueError):
        b.compare(a, rows, protect=["other"])


def test_lazy_token_binding(monkeypatch):
    a, e = configured()
    b = a.calibrate(
        example(documents=["The coin"], answer=0), min_groups=1, token_budget=20
    )
    b._receiver = a._receiver
    assert (
        b.ask(**DEMO, documents=["The coin"], token_budget=19)["status"]
        == "token_budget"
    )
    assert b.ask(**DEMO, documents=["The coin"], token_budget=200)["calls"] == 1
    b.close()
    e.fingerprint = "b" * 64
    monkeypatch.setattr(
        "origami.studio.session.Model.from_pretrained", lambda *args, **kw: a._receiver
    )
    with pytest.raises(ValueError, match="checkpoint"):
        b.ask(**DEMO, documents=["The coin"])


def test_failed_training_is_nonmutating(tmp_path, monkeypatch):
    a, e = configured()

    def fail(self, *args, **kw):
        e.adapter = "attached"
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(training.Trainer, "train", fail)
    with pytest.raises(RuntimeError, match="simulated"):
        a.train.lora(
            example(), validation=example(prompt="Other"), out=tmp_path / "train"
        )
    assert e.adapter is None and not list(tmp_path.iterdir())


def test_training_preflight(tmp_path):
    a = Origami("smol")
    with pytest.raises(ValueError, match="Overlapping"):
        a.train.lora(example(), validation=example(), out=tmp_path / "dup")
    with pytest.raises(ValueError, match="protected"):
        a.train.lora(
            example(),
            validation=example(prompt="Other"),
            protect=["other"],
            out=tmp_path / "bad",
        )
    assert a._receiver is None


def test_retained_bundle(tmp_path):
    a = Origami().calibrate(here / "pilot.jsonl")
    root = a.save(tmp_path / "v1")
    b = Origami.load(root)
    assert b.describe() == a.describe()
    config = (root / "session.json").read_text()
    assert "parcels" not in config
    with pytest.raises(FileExistsError):
        a.save(root)
    p = root / "profile.json"
    original = tmp_path / "copy"
    p.rename(original)
    p.symlink_to(original)
    with pytest.raises(ValueError, match="integrity"):
        Origami.load(root)
    p.unlink()
    p.write_text(original.read_text() + " ")
    with pytest.raises(ValueError, match="integrity"):
        Origami.load(root)


def test_shape_and_manifest(tmp_path):
    root = Origami().save(tmp_path / "model")
    m = root / "manifest.json"
    mf = json.loads(m.read_text())
    check = digest(m)
    m.write_text(json.dumps(mf))
    with pytest.raises(ValueError, match="replaced"):
        verified(root, check)
    mf["sha256"]["../injected"] = "x"
    m.write_text(json.dumps(mf))
    with pytest.raises(ValueError, match="unexpected|Unexpected"):
        Origami.load(root)


def test_cli(capsys, tmp_path):
    main(["demo", "--explain"])
    assert json.loads(capsys.readouterr().out)["answer"] == "coin"
    main(["calibrate", str(here / "pilot.jsonl"), "--out", str(tmp_path / "run")])
    assert json.loads(capsys.readouterr().out)["routes"]
    main(
        [
            "compare",
            str(here / "check.jsonl"),
            "--bundle",
            str(tmp_path / "run"),
            "--against",
            str(tmp_path / "run"),
        ]
    )
    assert json.loads(capsys.readouterr().out)["lost"] == []
    with pytest.raises(SystemExit):
        main(["ask", str(tmp_path / "absent")])
    assert "Traceback" not in capsys.readouterr().err


def test_training_roundtrip(tmp_path):
    pytest.importorskip("torch")
    base = Origami()
    original = base.describe()
    fitted = base.train.compiler(here / "teach.jsonl", epochs=2, contrast=0.3)
    assert fitted.report["operation"] == "fit"
    adapted = base.train.compiler(here / "teach.jsonl", update=True)
    b = adapted.calibrate(here / "pilot.jsonl")
    loaded = Origami.load(b.save(tmp_path / "good"))
    result = loaded.compare(base, here / "check.jsonl", protect=["handoffs"])
    assert result["candidate"]["complete"] == 4 and len(result["gained"]) == 4
    assert result["protected_damage"] == [] and original == base.describe()
    with pytest.raises(ValueError, match="Overlapping"):
        loaded.evaluate(here / "teach.jsonl")


def test_audit_items_stay_out_of_calibration():
    a = Origami()
    b = a.calibrate(here / "pilot.jsonl")
    assert b.report["calls"] == 0 and b.report["tokens"] == 0
    assert "items" not in json.dumps(b.report)
    case = b.evaluate(here / "check.jsonl")["tasks"]["story/choice/handoffs"]["items"][
        0
    ]
    assert case["prediction"] is None and case["target"] == "cup"
