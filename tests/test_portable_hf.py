"""Actual model integration, fully synthetic parameters and offline tokenizer."""

import pytest
import numpy as np
from origami import check_cache, from_pretrained

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")


@pytest.mark.parametrize("family", ["Llama", "Qwen2", "Qwen3", "Mistral"])
def test_local_causal_lm(tmp_path, family):
    from tokenizers import Tokenizer, models, pre_tokenizers

    raw = Tokenizer(
        models.WordLevel(
            {
                "<unk>": 0,
                "<eos>": 1,
                "red": 2,
                "blue": 3,
                "green": 4,
                "a": 5,
                "boat": 6,
            },
            unk_token="<unk>",
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = tr.PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>"
    )
    tok.save_pretrained(tmp_path)
    torch.manual_seed(17)
    cfg = getattr(tr, family + "Config")(
        vocab_size=7,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        bos_token_id=0,
        eos_token_id=1,
    )
    model = getattr(tr, family + "ForCausalLM")(cfg).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    prompt = "a red boat"
    ids = tok.encode(prompt)
    with torch.inference_mode():
        ref = model.generate(
            input_ids=torch.tensor([ids]),
            do_sample=False,
            max_new_tokens=4,
            pad_token_id=1,
        )
    with from_pretrained(tmp_path, device="cpu") as m:
        b = m._backend
        assert b.encode(prompt) == ids
        result = m.sensitivity(prompt, "a blue boat", choices=(" red", " blue"), target=" blue")
        assert result.restored and result.sites[-1]["matches_reference"]
        assert result.work["prefills"] == 15
        assert all(not layer._forward_hooks for layer in b.layers)
        assert check_cache(b.model, torch.tensor([ids]), steps=2).use_cache
        assert m.states([prompt]).shape == (1, m.width)
        assert m.generate(prompt, max_new_tokens=4) == tok.decode(
            ref[0, len(ids) :], skip_special_tokens=True
        )
        assert all(not p.requires_grad for p in b.model.parameters())
        head = b.model.get_output_embeddings()
        hooks = len(head._forward_pre_hooks)
        sample = []
        _, raw, _ = m._run(ids, steps=2, readout=sample.append)
        assert len(sample) == 1
        collected, first, _ = m._run(ids, measure=True, positions=[0, len(ids) - 1])
        assert all(h.shape == (2, 32) for h in collected.values())
        np.testing.assert_allclose(first, raw, atol=1e-6)
        np.testing.assert_allclose(b.project(sample[0]), raw, atol=1e-6)
        change = np.arange(32, dtype="f") / 30
        _, edited, _ = m._run(ids, readout=lambda x: x + change)
        with torch.no_grad():
            expected = head(torch.tensor(sample[0] + change)).cpu().numpy()
        np.testing.assert_allclose(edited, expected, atol=2e-6)
        assert not np.allclose(edited, raw)

        def fault(x):
            raise RuntimeError("receiver fault")

        with pytest.raises(RuntimeError, match="receiver fault"):
            m._run(ids, readout=fault)
        assert len(head._forward_pre_hooks) == hooks
        np.testing.assert_allclose(m._run(ids, steps=2)[1], raw, atol=1e-6)
        r = m.learn([("red", "blue")])
        count = m.work
        trace = m.sweep("red", r)
        assert trace["reads"] == m.work["prefills"] - count["prefills"] == 10
        assert m.work["edits"] - count["edits"] == 8 and trace["restored"]
        orig = m._run(tok.encode("red"))[1]
        p = np.exp(orig - orig.max())
        assert trace["winners"][0]["id"] == p.argmax()
        assert trace["series"][0]["values"][0] == pytest.approx(p.max() / p.sum())
        with pytest.raises(ValueError):
            m.sweep("red", r, layer=-1)
        a = m.audit("red", r)
        assert a["restored"] and a["repeatable"] and a["max_logit_change"] > 0
        t = m.reconstruct("red", r)
        assert m.match(t, ["green", "blue"]).answer == "blue"
        assert m.generate(
            prompt, max_new_tokens=4, relation=r, strength=0
        ) == m.generate(prompt, max_new_tokens=4)
        before = [len(block._forward_hooks) for block in b.layers]

        def fail(*args):
            raise ValueError("injected")

        hook = b.layers[-1].register_forward_hook(fail)
        try:
            with pytest.raises(ValueError, match="injected"):
                m.audit("red", r)
        finally:
            hook.remove()
        assert [len(block._forward_hooks) for block in b.layers] == before
        assert m.audit("red", r)["restored"]
        assert all(
            torch.equal(x, y) for x, y in zip(b.model.parameters(), model.parameters())
        )

    # Observe the loaded model directly, including every decode step, with
    # no checkpoint reload or parameter changes.
    from origami import from_torch

    before = [len(b._forward_hooks) for b in model.model.layers]
    with from_torch(model, tok) as runtime:
        baseline = runtime.reply(prompt, chat=False, max_new_tokens=4)
        assert baseline.text == tok.decode(ref[0, len(ids) :], skip_special_tokens=True)
        assert len(baseline.observations) == 3
        assert all(
            v["steps"] == baseline.work["generated_tokens"]
            for v in baseline.observations.values()
        )
        runtime.remember("a blue boat")
        first = runtime.reply("boat", chat=False, max_new_tokens=3)
        second = runtime.reply("boat", chat=False, max_new_tokens=3)
        assert first.text == second.text and second.work["reused_tokens"] > 0
        assert first.work["cache_bytes"] > 0
        runtime.clear()
        assert runtime.cache_bytes == 0 and runtime.records() == ()

        def reject(*args):
            raise RuntimeError("decode interrupted")

        broken = model.model.layers[-1].register_forward_hook(reject)
        try:
            with pytest.raises(RuntimeError, match="interrupted"):
                runtime.generate("boat", max_new_tokens=2)
        finally:
            broken.remove()
    assert [len(b._forward_hooks) for b in model.model.layers] == before
    with pytest.raises(ValueError, match="eval"):
        from_torch(model.train(), tok)
    with from_pretrained(tmp_path, device="cpu", autonomous=True) as app:
        assert app.generate(prompt, max_new_tokens=4) == baseline.text


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_checkpoint_completeness(tmp_path, sharded, tied):
    """A reusable fingerprint covers every parameter actually loaded."""
    from tokenizers import Tokenizer, models
    from safetensors.torch import load_file, save_file
    import json

    tok = tr.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({"unk": 0, "a": 1, "b": 2}, unk_token="unk")
        ),
        unk_token="unk",
    )
    tok.save_pretrained(tmp_path)
    cfg = tr.LlamaConfig(
        vocab_size=3,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        tie_word_embeddings=tied,
    )
    tr.LlamaForCausalLM(cfg).save_pretrained(
        tmp_path, max_shard_size="12KB" if sharded else "1GB"
    )
    for seed in (11, 22):
        torch.manual_seed(seed)
        with from_pretrained(tmp_path, device="cpu", backend="hf") as m:
            if seed == 11:
                profile, x = m.profile, m.states(["a", "b"])
            else:
                assert m.profile == profile
                np.testing.assert_array_equal(m.states(["a", "b"]), x)
    key = "model.layers.1.mlp.down_proj.weight"
    file = tmp_path / "model.safetensors"
    if sharded:
        index = tmp_path / "model.safetensors.index.json"
        data = json.loads(index.read_text())
        file = tmp_path / data["weight_map"].pop(key)
        index.write_text(json.dumps(data))
    tensors = load_file(file)
    tensors.pop(key)
    save_file(
        {k: v.clone() for k, v in tensors.items()}, file, metadata={"format": "pt"}
    )
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        from_pretrained(tmp_path, device="cpu", backend="hf")
