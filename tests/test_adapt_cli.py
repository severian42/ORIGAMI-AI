"""Offline end-to-end CLI including fresh-process-compatible checkpoint restore."""

import json
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers
from safetensors.torch import load_file
from origami.cli import main


def test_adapt_resume(tmp_path):
    model = tmp_path / "base"
    vocab = ["<unk>", "<eos>", "topic"] + [str(i) for i in range(32)]
    tokenizer = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>"
    ).save_pretrained(model)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
        )
    ).save_pretrained(model)
    for j, split in enumerate(("train", "probe", "gate")):
        with (tmp_path / (split + ".jsonl")).open("w") as f:
            for i in range(8):
                print(
                    json.dumps(
                        dict(
                            prompt=f"topic {i+j*8}",
                            completion=f" {i%4}",
                            source=f"source{i%4}",
                            skill=f"skill{i%4}",
                        )
                    ),
                    file=f,
                )
    args = [
        "adapt",
        "--model",
        str(model),
        "--data",
        str(tmp_path),
        "--threads",
        "1",
        "--device",
        "cpu",
        "--policy",
        "pair",
        "--layers",
        "1",
        "--window",
        "1",
    ]
    for name, n in [("full", 13), ("first", 11), ("last", 2)]:
        extra = (
            ["--resume", str(tmp_path / "first/session.pt")] if name == "last" else []
        )
        main(args + ["--windows", str(n), "--out", str(tmp_path / name)] + extra)

    def weights(name):
        return load_file(tmp_path / name / "model/adapter_model.safetensors")

    resumed = weights("last")
    for key, value in weights("full").items():
        assert torch.equal(value, resumed[key])
    events = [
        json.loads(line)
        for line in (tmp_path / "last/trace.jsonl").read_text().splitlines()
    ]
    assert events[0]["initial_step"] == 11
    assert events[-1]["step"] == 13
    assert events[-2]["pair_active"]
    main(args + ["--windows", "1", "--out", str(tmp_path / "fast"), "--fast-probe"])

    def labels(name):
        return json.loads(
            (tmp_path / name / "trace.jsonl").read_text().splitlines()[2]
        )["after"]["label"]

    assert labels("fast") == pytest.approx(labels("full"), abs=1.0e-5)
    with pytest.raises(SystemExit):
        main(
            args
            + [
                "--windows",
                "1",
                "--resume",
                str(tmp_path / "fast/session.pt"),
                "--out",
                str(tmp_path / "invalid"),
            ]
        )
