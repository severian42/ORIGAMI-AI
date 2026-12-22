"""Offline generation invariants. Model fixtures use tiny random weights."""

import json
from importlib.resources import files

import pytest
from origami.learning import GenerationSettings, GenerativeTrainer
from origami.learning.generative import (
    compare,
    encode_rows,
    divergence,
    contrast,
    rank,
    group_examples,
)


def test_generation_contract():
    for spec in (
        dict(tokens=0),
        dict(stop="auto"),
        dict(lr=float("nan")),
        dict(steps=7),
        dict(batch=-1),
        dict(max_lost=-1),
    ):
        with pytest.raises(ValueError):
            GenerationSettings(**spec)
    a = ([1], [5, 6, 7], "one", "p")
    b = ([2], [5, 8, 7], "two", "p")
    assert divergence([a, b]) == [(0, 1, 6, 8)]
    with pytest.raises(ValueError):
        divergence([a, a])
    with pytest.raises(ValueError):
        group_examples([a])
    with pytest.raises(ValueError):
        group_examples([a, a])
    result = compare([a, b], ["one", None], [None, "two"])
    assert (
        result["initial"]
        == result["correct"]
        == result["lost"]
        == result["gained"]
        == 1
    )
    assert result["both"] == 0
    perfect = compare([a, b], ["one", "two"], [None, None])
    assert not rank(dict(target=perfect, old=result), 0)[0]
    assert rank(dict(target=perfect, old=result), 1)[0]


def test_report_replay():
    from origami.workbench.app import page

    d = json.loads(files("origami.workbench").joinpath("generation.json").read_text())
    assert d["schema"] == "origami.generation.v1"
    assert d["audit"]["target"]["pairs"] == 128
    assert len(d["trials"]) == 4 and d["selected"] == 24
    assert not any(k in d for k in ("baseline_text", "final_text", "profile"))
    assert 'id="genReset"' in page()


def test_pair_penalty():
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 1, 3), requires_grad=True)
    index = [(0, 0, 1, 2)]
    loss = contrast(x, index)
    torch.testing.assert_close(
        loss, contrast(x + torch.tensor([0.0, 100.0, -20.0]), index)
    )
    loss.backward()
    assert x.grad[0, 0, 1] < 0 < x.grad[0, 0, 2]
    assert contrast(x - x.grad, index) < loss
    assert contrast(x + x.grad, index) > loss


def tiny(tmp_path, family="Llama"):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    base = tmp_path / "base"
    words = ["<unk>", "<eos>", "red", "blue", "green", "answer", "more"] + [
        str(i) for i in range(50)
    ]
    raw = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = tr.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>"
    )
    tok.save_pretrained(base)
    torch.manual_seed(512)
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
    return base


def rows(i):
    return [
        dict(
            prompt=("more " * (j % 3)) + str(j),
            answer="answer " + ("red" if j % 2 else "blue"),
            pair=str(j // 2),
        )
        for j in range(i, i + 4)
    ]


def cfg(mode="relational"):
    return GenerationSettings(
        steps=2,
        check_every=1,
        batch=4,
        replay_batch=2,
        decode_batch=4,
        tokens=6,
        max_length=32,
        strategy=mode,
    )


@pytest.mark.parametrize("family", ["Llama", "Qwen2", "Qwen3", "Mistral"])
def test_causal_loss_greedy_and_full_gradient(tmp_path, family):
    base = tiny(tmp_path, family)
    import torch

    with GenerativeTrainer(base, device="cpu") as model:
        model.cfg = cfg()
        model.work = dict(fit_positions=0, vocab_rows=0, decode_positions=0)
        batch = encode_rows(model.tok, rows(0), set(), cfg(), 4)
        predictions = model._decode(batch)
        model.net.requires_grad_(True)
        logits, labels = model._forward(batch)
        for i, (q, y, _, _) in enumerate(batch):
            with torch.no_grad():
                ref = model.net(torch.tensor([q + y])).logits[0, len(q) - 1 : -1]
                torch.testing.assert_close(logits[i], ref, atol=1e-5, rtol=1e-5)
                assert labels[i].tolist() == y
                prompt = torch.tensor([q])
                ids = model.net.generate(
                    prompt,
                    attention_mask=torch.ones_like(prompt),
                    max_new_tokens=6,
                    do_sample=False,
                    pad_token_id=1,
                )[0, len(q) :].tolist()
                answer = (
                    model.tok.decode(
                        ids[:-1], clean_up_tokenization_spaces=False
                    ).strip()
                    if ids[-1] == 1
                    else None
                )
                assert predictions[i] == answer
        torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), labels.flatten()
        ).backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.net.parameters()
        )
        for layer in model.net.model.layers:
            assert layer.mlp.down_proj.weight.grad.norm() > 0
        assert model.net.get_input_embeddings().weight.grad.norm() > 0


@pytest.mark.parametrize("mode", ["sft", "replay", "distill", "relational", "shuffled"])
def test_training_and_audit(tmp_path, mode):
    base = tiny(tmp_path)
    import torch

    with GenerativeTrainer(base, device="cpu") as m:
        gate = {"target": rows(4), "retained": rows(8)}
        with pytest.raises(ValueError, match="overlap"):
            m.fit(rows(0), gate, replay=rows(0), settings=cfg(mode))
        state = torch.random.get_rng_state()
        r = m.fit(rows(0), gate, replay=rows(12), settings=cfg(mode))
        assert torch.equal(state, torch.random.get_rng_state())
        assert r["work"]["fit_positions"] and r["steps"][0][1] > 0
        with pytest.raises(RuntimeError):
            m.save_verified(tmp_path / "unverified")
        with pytest.raises(ValueError):
            m.audit({"target": rows(4), "retained": rows(16)})
        with pytest.raises(ValueError):
            m.audit({"target": rows(20)})
        audit = m.audit({"target": rows(16), "retained": rows(20)})
        assert set(audit) == set(gate) and m.report()["audit"] == audit
        with pytest.raises(RuntimeError):
            m.fit(rows(0), gate, replay=rows(12), settings=cfg(mode))
        m.save_report(tmp_path / "report.json")
        assert "answer red" not in (tmp_path / "report.json").read_text()
        m.save_pretrained(tmp_path / "native")
        with pytest.raises(FileExistsError):
            m.save_pretrained(base)
        m.restart()
        for k, p in m.net.state_dict().items():
            assert torch.equal(p, m._base[k])
    with pytest.raises(RuntimeError):
        m.fit(rows(0), gate, settings=cfg())


def test_release_gate_requires_no_gross_losses(tmp_path):
    with GenerativeTrainer(tiny(tmp_path), device="cpu") as m:
        m._report = dict(
            audit=dict(
                target=dict(n=10, initial=1, correct=9, pairs=5, both=4),
                old=dict(initial=3, lost=1),
            )
        )
        assert not m.acceptance()["passed"]
        with pytest.raises(ValueError, match="lost"):
            m.save_verified(tmp_path / "rejected")
        assert not (tmp_path / "rejected").exists()
        m._report["audit"]["old"]["lost"] = 0
        assert m.acceptance()["passed"]
        m._report["audit"]["old"]["initial"] = 0
        assert not m.acceptance()["passed"]


def test_failed_step_restores_original(tmp_path, monkeypatch):
    base = tiny(tmp_path)
    import torch

    with GenerativeTrainer(base, device="cpu") as m:
        observe = m._measure

        def fail(data):
            if m.net.training:
                assert any(
                    not torch.equal(x, m._base[k])
                    for k, x in m.net.state_dict().items()
                )
                raise ArithmeticError("Injected checkpoint failure")
            return observe(data)

        monkeypatch.setattr(m, "_measure", fail)
        with pytest.raises(ArithmeticError, match="checkpoint failure"):
            m.fit(rows(0), dict(target=rows(4)), replay=rows(12), settings=cfg())
        assert all(torch.equal(x, m._base[k]) for k, x in m.net.state_dict().items())
        with pytest.raises(RuntimeError):
            m.save_pretrained(tmp_path / "failed")


def test_probe_split_and_arithmetic_scoring():
    """Exercise the source-distribution example without importing model packages."""
    from pathlib import Path
    import runpy

    ex = Path(__file__).resolve().parents[1] / "examples" / "generative"
    cases = runpy.run_path(str(ex / "cases.py"))
    train, mon, replay = cases["training"]()
    test = cases["tests"]()
    rows_all = train + replay + [r for d in (mon, test) for v in d.values() for r in v]
    assert len({r["prompt"].strip().casefold() for r in rows_all}) == len(rows_all)
    assert len(test["target"]) == 256
    other = runpy.run_path(str(ex / "transfer.py"))
    probes = other["probes"]()
    assert len(probes) == 120 and all(
        other["correct"](item, item[2]) for item in probes
    )
    assert not {r["prompt"] for r in rows_all}.intersection(
        {item[1] for item in probes}
    )
    signature = other["signature"]
    assert signature("x*x", "x") == signature("x**2", "x")
    assert signature("x**9", "x") is None and signature("f(x)", "x") is None
    assert signature("1/0", "x") is None


def test_missing_stop_and_overlength(tmp_path):
    with GenerativeTrainer(tiny(tmp_path), device="cpu") as m:
        with pytest.raises(ValueError, match="truncation"):
            encode_rows(m.tok, [{"prompt": "1", "answer": "red " * 9}], set(), cfg(), 4)
        with pytest.raises(ValueError, match="single-line"):
            encode_rows(
                m.tok,
                [{"prompt": "1", "answer": "red\nblue"}],
                set(),
                GenerationSettings(stop="line"),
                4,
            )
        data = encode_rows(
            m.tok, [{"prompt": "1", "answer": "red\nblue"}], set(), cfg(), 4
        )
        assert data[0][1][-1] == m.tok.eos_token_id
