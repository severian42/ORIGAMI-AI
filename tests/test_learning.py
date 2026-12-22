import json
import numpy as np
import pytest
from origami.learning import (
    Controller,
    Frame,
    Settings,
    AdaptiveTrainer,
    export_update,
    questions,
)
from origami.learning.core import MODES, regression, receiver
from origami.learning.trainer import audit_skill


def sample():
    rng = np.random.default_rng(32)
    x = rng.normal(size=(20, 2, 9))
    h = rng.normal(size=(20, 2, 4))
    head = rng.normal(size=(2, 4))
    scale = rng.normal(size=4)
    frame = Frame.from_hidden(x, h, np.arange(20) % 2, head, scale, 1e-5, "ck")
    return frame, x, h, head, scale


def test_receiver_closed_form_and_control():
    f, x, h, head, scale = sample()
    a = np.arange(9) * 0.1
    w = receiver(head, scale)
    z = h + x @ np.outer(a, w / (w @ w))
    exact = (z / np.sqrt((z * z).mean(-1, keepdims=True) + 1e-5) * scale) @ head.T
    np.testing.assert_allclose(f.score(a), exact[..., 0] - exact[..., 1], atol=1e-12)
    y = f.y[:, None] * [1.0, -1.0] - f.q
    data = f.x.reshape(-1, 9)
    conventional = np.linalg.solve(data.T @ data + 0.2 * np.eye(9), data.T @ y.ravel())
    np.testing.assert_allclose(
        regression(f.x, y, np.ones(20), 1, 0.1), conventional, atol=1e-11
    )
    with pytest.raises(ValueError):
        receiver(head * 0, scale)


@pytest.mark.parametrize("mode", MODES)
def test_balanced_memory_and_checkpoint_selection(mode):
    c = Controller(Settings(strategy=mode, memory=6, max_drop=0))
    f = sample()[0]
    for i in range(3):
        step = c.advance(str(i), f.take(slice(14)), f.take(slice(14, None)))
        assert len(step["trials"]) == 6 and step["memory_items"] <= 6
        assert all(
            t["feasible"] == all(d <= 1e-10 for d in t["peak_drop"].values())
            for t in step["trials"]
        )
        if step["selected"]:
            assert step["trials"][step["selected"] - 1]["feasible"]
    assert [len(v[0].y) for v in c.bank.values()] == [2, 2, 2]
    with pytest.raises(ValueError):
        c.advance("1", f, f)
    with pytest.raises(ValueError):
        Settings(max_drop=float("nan"))


def test_conflicting_lessons_and_rollback(monkeypatch):
    x = np.tile(np.array([[[1.0], [-1.0]]]), (8, 1, 1))

    def data(sign):
        return Frame(x, np.zeros((8, 2)), 0.01, np.full(8, sign), 1, "a")

    c = Controller(Settings(strategy="sequential", max_drop=0))
    c.advance("first", data(1), data(1))
    assert c.best["first"] == 1
    previous = c.a.copy()
    s = c.advance("opposite", data(-1), data(-1))
    assert any(not t["feasible"] for t in s["trials"])
    assert s["metrics"]["first"]["accuracy"] == 1
    before = c.a.copy()

    def corrupt(*args):
        raise FloatingPointError

    monkeypatch.setattr(c, "_proposal", corrupt)
    with pytest.raises(FloatingPointError):
        c.advance("invalid", data(1), data(1))
    np.testing.assert_array_equal(before, c.a)
    assert len(c.history) == 2
    scores = [data(1).score(a) for a in (np.zeros(1), previous, -previous, previous)]
    a = audit_skill(scores, np.ones(8), 1)
    assert a["worst_drop"] == 1 and a["forgetting"] == 0
    assert a["retention"]["lost"] == 0


def test_training_workbench():
    from importlib.resources import files
    from origami.workbench.app import page

    obj = json.loads(files("origami.workbench").joinpath("training.json").read_text())
    assert obj["schema"] == "origami.training.v1" and len(obj["stages"]) == 4
    assert sum(x["history"][0]["items"] for x in obj["audit"].values()) == 1657
    assert all(len(x["history"]) == 5 for x in obj["audit"].values())
    assert 'id="trainingPanel"' in page() and "/*TRAINING*/" not in page()


@pytest.mark.parametrize("family", ["Llama", "Qwen2", "Qwen3", "Mistral"])
def test_actual_hf_export_and_audit(tmp_path, family, monkeypatch):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    base = tmp_path / "base"
    words = ["<unk>", "<eos>", "A", "B", "Answer", "yes", "no", ":", "."] + [
        str(i) for i in range(30)
    ]
    raw = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = tr.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>"
    )
    tok.save_pretrained(base)
    torch.manual_seed(93)
    cfg = getattr(tr, family + "Config")(
        vocab_size=len(words),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        bos_token_id=0,
        eos_token_id=1,
    )
    getattr(tr, family + "ForCausalLM")(cfg).eval().save_pretrained(
        base, safe_serialization=True
    )

    def rows(i):
        return [
            {"prompt": str(j), "answer": j % 2, "choices": ["yes", "no"]}
            for j in range(i, i + 4)
        ]

    with AdaptiveTrainer(base, device="cpu") as t:
        with pytest.raises(RuntimeError):
            t.save_update(tmp_path / "empty")
        with pytest.raises(ValueError):
            t.fit_task("bad", rows(0), rows(0))
        assert not t.report()["work"]["tokens"]
        assert t.evaluate(rows(24))["items"] == 4
        t.fit_task("one", rows(0), rows(4))
        with pytest.raises(ValueError):
            t.fit_task("two", rows(0), rows(8))
        t.fit_task("two", rows(8), rows(12))
        audit = t.audit({"one": rows(16), "two": rows(20)})
        assert len(audit["one"]["history"]) == 3
        with pytest.raises(RuntimeError):
            t.fit_task("three", rows(20), rows(24))
        assert "prompt" not in t.save_report(tmp_path / "report.json").read_text()
        update = t.save_update(tmp_path / "u.safetensors")
        ref = t._active.down.weight.clone()
        f = t._capture(t._prepare(rows(24), 8, set()))
        expected = f.score(t._controller.a)
        t.save_pretrained(tmp_path / "native")
        with pytest.raises(FileExistsError):
            t.save_pretrained(base)

        def fail(*args, **kwargs):
            raise OSError("test failure")

        monkeypatch.setattr(t._active.model, "save_pretrained", fail)
        with pytest.raises(OSError):
            t.save_pretrained(tmp_path / "partial")
        assert (
            torch.equal(t._active.down.weight, ref)
            and not (tmp_path / "partial").exists()
        )
    with pytest.raises(RuntimeError):
        t.report()
    export_update(base, update, tmp_path / "from_update")
    for directory in ["native", "from_update"]:
        m = tr.AutoModelForCausalLM.from_pretrained(
            tmp_path / directory, local_files_only=True
        ).eval()
        with torch.inference_mode():
            ids = torch.tensor(
                [
                    tok.encode(text, add_special_tokens=False)
                    for row in rows(24)
                    for text in questions(row)
                ]
            )
            logits = m(ids).logits[:, -1]
            np.testing.assert_allclose(
                (logits[:, 2] - logits[:, 3]).numpy().reshape(-1, 2),
                expected,
                atol=1e-5,
            )
    (base / "extra.txt").write_text("changed")
    with pytest.raises(ValueError, match="Wrong base"):
        export_update(base, update, tmp_path / "wrong")


def test_protect_collateral_correct_answers():
    x = np.array([[[1.0], [-1.0]]])
    anchor = Frame(x, np.array([[0.01, -0.01]]), 0.1, np.array([1.0]), 1, "ck")
    lesson = Frame(x, np.zeros((1, 2)), 0.1, np.array([-1.0]), 1, "ck")
    for protected in (False, True):
        c = Controller()
        if protected:
            assert c.protect(anchor) == 2
        s = c.advance("new", lesson, lesson)
        assert bool(s["selected"]) != protected
        if protected:
            assert all(
                t["protected"]["lost"] == 2 and not t["feasible"] for t in s["trials"]
            )
        with pytest.raises(ValueError):
            c.protect(anchor)
