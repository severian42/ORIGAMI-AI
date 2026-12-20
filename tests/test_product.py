"""Public release contracts. Does not import MLX or require checkpoints."""

from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import json
import pytest
from origami import Origami, Settings
from origami.studio.cli import DEMO
from origami.cli import main
from origami.integrated.runtime import digest

here = Path(__file__).resolve().parents[1] / "examples"
old = here / "v04"
q = json.loads((old / "request.json").read_text())
docs = dict(
    prompt="Who?", documents=["Mira leads.", "Sam left."], choices=["Mira", "Sam"]
)


def test_lazy():
    m = Origami.load("SmolLM3-3B").enable(context_management=True)
    assert m.preview(**docs)["sources"] == [0, 1]
    assert not m.describe()["loaded"]
    assert m.generate("hello", max_calls=0)["status"] == "call_budget"
    assert not m.describe()["loaded"]


@pytest.mark.parametrize(
    "invalid",
    [
        dict(mode="bogus"),
        dict(cache_bytes=1.0),
        dict(verification=1),
        dict(cache_bytes=30 << 30),
        dict(no_option=True),
        dict(policy="missing"),
    ],
)
def test_invalid_settings_rollback(invalid):
    a = Origami()
    with pytest.raises((ValueError, TypeError)):
        a.enable(**invalid)
    assert a.settings == Settings()


def test_update_and_private_snapshots(tmp_path):
    a = Origami()
    k = a.remember("Old contact Alice.", pinned=True)
    cut = a.snapshot
    a.remember("New contact Bill.", pinned=True, replaces=k)
    assert a.preview("contact", at=cut)["sources"] == [0]
    assert a.preview("contact")["sources"] == [1]
    assert a.preview("contact", history=True)["sources"] == [0, 1]
    assert "Alice" not in a.preview(**docs)["prompt"]
    with pytest.raises(ValueError):
        a.preview(**docs, at=1)
    public = a.save(tmp_path / "small")
    assert "Alice" not in (public / "session.json").read_text()
    assert Origami.load(public).snapshot == 0
    private = Origami.load(a.save(tmp_path / "private", include_memory=True))
    assert private.preview("contact") == a.preview("contact")
    a.forget()
    assert not a.snapshot and private.snapshot == 2


def test_legacy(tmp_path):
    path = Origami().save(tmp_path / "old")
    meta = json.loads((path / "session.json").read_text())
    meta.pop("product")
    (path / "session.json").write_text(json.dumps(meta))
    m = json.loads((path / "manifest.json").read_text())
    m["schema"] = "origami.local/1"
    m["sha256"]["session.json"] = digest(path / "session.json")
    (path / "manifest.json").write_text(json.dumps(m))
    assert Origami.load(path).ask(**DEMO)["answer"] == "coin"


def test_batch_cpu_and_input_validation():
    a = Origami()
    out = a.batch([DEMO, dict(prompt="hello")], max_reads=0, max_tokens_total=1)
    assert out["answered"] == 1 and out["calls"] == out["tokens"] == 0
    with pytest.raises(TypeError):
        a.batch([dict(**DEMO, answer="coin")], max_reads=1)
    with pytest.raises(ValueError):
        a.batch([], max_reads=1)
    with pytest.raises(ValueError):
        a.batch([DEMO], max_reads=True)


@pytest.mark.parametrize("route", ["adaptive", "consensus"])
def test_refuses_when_insufficient(route):
    a = Origami.load("lfm")
    assert a.ask(**docs, route=route, max_calls=1)["status"] == "call_budget"
    assert not a.describe()["loaded"]


def test_enforced_policy():
    a = Origami.load("lfm").enable(verification=True, adaptive_inference=True)
    assert a.ask(**docs, max_calls=1)["status"] == "call_budget"
    with pytest.raises(ValueError):
        a.ask(**docs, route="adaptive")
    a.enable(verification=False, require_evidence=True)
    assert a.ask("Unsupported?")["status"] == "insufficient_evidence"
    with pytest.raises(ValueError):
        a.ask(**docs, route="direct")
    assert not a.describe()["loaded"]


def test_verify_aggregation(monkeypatch):
    a = Origami.load("smol").enable(verification=True)
    answers = iter(["Sam", "Mira", "Sam", "Sam"])

    def ask(*args, **kw):
        return dict(
            status="ok",
            answer=next(answers),
            calls=1,
            sources=[0, 1],
            flags=[],
            prompt_tokens=20,
        )

    monkeypatch.setattr(a, "_context", lambda timeline: SimpleNamespace(ask=ask))
    out = a.ask(**docs, token_budget=40)
    assert (
        out["calls"] == 2
        and out["status"] == "reader_disagrees"
        and out["answer"] is None
    )
    assert out["prompt_tokens"] == 40
    out = a.batch([docs, docs], max_reads=3, max_tokens_total=40)
    assert out["answered"] == 1 and out["tokens"] == 40 and out["calls"] == 2
    assert out["results"][1]["status"] == "call_budget"


def test_adaptive_no_unbilled_reads(monkeypatch):
    from origami.adaptive import engine

    a = Origami.load("lfm").enable(adaptive_inference=True)
    e = SimpleNamespace(kind="lfm3", max_length=2048, encode=lambda t: [1] * 20)
    a._receiver = SimpleNamespace(engine=e)
    billed = []

    def read(e, plans, actions):
        billed.extend(actions)
        return [dict(aligned=[1.0, 1.0], lengths=[20, 20])], dict(
            tokens=40, padded=40, batches=1
        )

    monkeypatch.setattr(engine, "observe", read)
    monkeypatch.setattr(engine, "decide", lambda *args: ([{}], [1]))
    for limit, want in [(39, 0), (40, 2), (79, 2), (80, 4)]:
        billed.clear()
        t = a.ask(**docs, token_budget=limit)
        assert t["calls"] == want == 2 * len(billed)
        assert t["prompt_tokens"] <= limit


def test_unsuccessful_chat_never_appends():
    a = Origami()
    assert a.chat("Hello")["answer"] is None and a.snapshot == 0
    with pytest.raises(ValueError):
        a.chat("historical", at=0)


def test_conflicting_session_policy():
    a = Origami().calibrate(old / "pilot.jsonl").enable(verification=True)
    with pytest.raises(ValueError):
        a.ask(**q)


def test_public_compiler_cycle(tmp_path):
    pytest.importorskip("torch")
    base = Origami()
    cap = base.compile(old / "teach.jsonl", update=True)
    assert cap.ask(**q)["answer"] == "cup"
    reader = Origami.load("lfm").attach(cap.save(tmp_path / "skill"))
    assert reader.ask(**q)["answer"] == "cup"
    assert reader.ask(**dict(q, skill="other"), max_calls=0)["answer"] is None
    assert not reader.describe()["loaded"]
    assert base.ask(**q)["answer"] is None
    trained = cap.calibrate(old / "pilot.jsonl", max_calls=0)
    dest = tmp_path / "ok"
    result = trained.promote(
        base, old / "check.jsonl", out=dest, protect=["handoffs"], max_calls=0
    )
    assert result["accepted"] and len(result["comparison"]["gained"]) == 4
    loaded = Origami.load(dest)
    assert loaded.ask(**q)["answer"] == "cup"
    with pytest.raises(ValueError, match="Overlapping"):
        loaded.evaluate(old / "check.jsonl")
    bad = base.promote(
        trained, old / "check.jsonl", out=tmp_path / "bad", protect=["handoffs"]
    )
    assert "protected_damage" in bad["reasons"] and not (tmp_path / "bad").exists()
    with pytest.raises(ValueError):
        trained.promote(base, old / "teach.jsonl", out=tmp_path / "c")
    with pytest.raises(ValueError):
        Origami().attach(reader)


def test_isolation_and_exclusive_save(tmp_path):
    a = Origami()

    def save(i):
        try:
            return a.save(tmp_path / "dest")
        except FileExistsError:
            return None

    with ThreadPoolExecutor(4) as pool:
        assert sum(bool(t) for t in pool.map(save, range(12))) == 1
        assert sorted(pool.map(lambda i: a.remember(str(i)), range(40))) == list(
            range(40)
        )
    assert Origami.load(tmp_path / "dest").snapshot == 0


def test_protected_api_checks():
    a = Origami.load("smol")
    with pytest.raises(TypeError):
        a.train([], preserve_capabilities=True)
    with pytest.raises(ValueError):
        a.train([], strategy="guessed")
    assert not a.describe()["loaded"]


def test_cli(capsys, tmp_path):
    main(["demo"])
    assert json.loads(capsys.readouterr().out)["answer"] == "coin"
    main(["preview", str(here / "v09/request.json")])
    assert json.loads(capsys.readouterr().out)["units"] == "bytes"
    main(["batch", str(old / "request.json"), "--max-reads", "0"])
    assert json.loads(capsys.readouterr().out)["calls"] == 0
    with pytest.raises(SystemExit):
        main(["generate", str(old / "request.json")])
    assert "Traceback" not in capsys.readouterr().err
