import pytest, json

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from safetensors.torch import load_file
from origami import Config, finetune, apply_recipe, train, schedule
from origami.cli import main


def test_real_lora_path(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(2)
    model = tmp_path / "tiny"
    tokens = ["<unk>", "<eos>", "yes", "no", "prompt"] + [str(i) for i in range(32)]
    tok = Tokenizer(
        models.WordLevel({v: i for i, v in enumerate(tokens)}, unk_token="<unk>")
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>"
    ).save_pretrained(model)
    m = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tokens),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=32,
        )
    )
    m.save_pretrained(model)
    data = tmp_path / "data"
    data.mkdir()
    for j, k in enumerate(("train", "probe", "gate", "test")):
        rows = [
            dict(
                prompt=f"prompt {i + j * 8}",
                completion=" yes" if i % 2 else " no",
                skill="x" if i % 2 else "y",
                source="a" if i % 2 else "b",
            )
            for i in range(8)
        ]
        (data / (k + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = Config(batch=4, pilot=1, steps=2)
    out = tmp_path / "f"
    r = finetune(
        model, data, out, config, device="cpu", max_length=16, layers=1, lr=0.005
    )
    assert (out / "model/adapter_model.safetensors").exists()
    assert r["calls"][1]["supervised_tokens"] == 8
    (data / "test.jsonl").unlink()
    plan = tmp_path / "plan"
    main(
        [
            "plan",
            "--data",
            str(data),
            "--model",
            str(model),
            "--out",
            str(plan),
            "--device",
            "cpu",
            "--pilot",
            "1",
            "--steps",
            "2",
            "--batch",
            "4",
            "--lr",
            ".005",
            "--layers",
            "1",
            "--max-length",
            "16",
        ]
    )
    assert not (plan / "model").exists()
    for name in ["gate", "probe"]:
        (data / f"{name}.jsonl").unlink()
    apply_recipe(model, data, plan / "recipe.json", tmp_path / "applied", device="cpu")
    full = load_file(out / "model/adapter_model.safetensors")
    check = load_file(tmp_path / "applied/adapter_model.safetensors")
    assert all(torch.equal(v, check[k]) for k, v in full.items())
    train(
        model,
        data,
        tmp_path / "d",
        steps=1,
        batch=4,
        device="cpu",
        max_length=16,
        evaluate=False,
    )
    f = data / "train.jsonl"
    rows = list(map(json.loads, f.read_text().splitlines()))
    assert len(schedule(r["recipe"], rows)) == 8
    f.write_text("".join(json.dumps(r) + "\n" for r in rows[::-1]))
    with pytest.raises(ValueError, match="order"):
        apply_recipe(model, data, plan / "recipe.json", tmp_path / "bad")
