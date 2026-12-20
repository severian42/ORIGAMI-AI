"""Additional experimental text paths. Only short-answer self-audits are supported."""

from pathlib import Path
from types import SimpleNamespace
import inspect, json
import numpy as np
from .backend import AppleDecoder, TorchDecoder, identity
from .runtime import Runtime
from .session import Session


def _apple(root, config):
    from ..integrated.runtime import MLX
    from tokenizers import Tokenizer
    import mlx.core as mx
    import mlx.nn as nn

    t = config.get("text_config", config)
    family = config["model_type"]
    if (
        family not in ("lfm2", "lfm2_vl", "lfm3_omni")
        or t.get("model_type") not in ("lfm2", "lfm3")
        or "d1_attention" in config
    ):
        raise ValueError(
            "Expected a supported MLX LFM2, LFM2-VL or LFM3-Omni text tower"
        )
    if (
        config.get("quantization", {}).get("bits") != 8
        or t.get("tie_word_embeddings") is False
    ):
        raise ValueError("Expected an 8-bit checkpoint with tied embeddings")
    weights = {
        k.removeprefix("language_model."): v
        for k, v in mx.load(str(root / "model.safetensors")).items()
        if family == "lfm2" or k.startswith("language_model.")
    }
    if t["model_type"] == "lfm2":
        from mlx_lm.models.lfm2 import Model, ModelArgs

        net = Model(ModelArgs.from_dict(t))
        weights = net.sanitize(weights)
    else:
        from ..integrated.lfm3 import LanguageModel

        net = LanguageModel(SimpleNamespace(**t))
    nn.quantize(
        net,
        **config["quantization"],
        class_predicate=lambda path, module: path + ".scales" in weights,
    )
    net.load_weights(list(weights.items()), strict=True)
    net.freeze()
    net.eval()
    mx.eval(net.parameters())
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    b = AppleDecoder.__new__(AppleDecoder)
    e = MLX.__new__(MLX)
    e.mx = mx
    e.net = net
    e.tok = tok
    e.cfg = t
    e.kind = t["model_type"]
    e.limit = 20 * 10**9
    b.engine = e
    b.layers = net.layers
    b.depth = len(net.layers)
    b.width = t["hidden_size"]
    b.context = min(4096, t["max_position_embeddings"])
    b.kind = "mlx/" + e.kind
    b.device = "mlx"
    b.dtype = "mlx-native"
    b.decode = tok.decode
    b.eos = set(np.atleast_1d(t.get("eos_token_id", 7)).tolist())
    b.fingerprint = identity(
        [root / "model.safetensors", root / "config.json", root / "tokenizer.json"]
    )
    b.bos = [t["bos_token_id"]] if t.get("bos_token_id") is not None else []
    return b


def _torch(root, config):
    import torch
    from transformers import (
        AutoModelForImageTextToText,
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    family = config["model_type"]
    if family not in ("idefics3", "gemma4", "lfm3", "smollm3") or config.get(
        "quantization_config"
    ):
        raise ValueError("Use a dense Idefics3, Gemma4, LFM3 or SmolLM3 checkpoint")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Experimental text-hf path tested only on Apple MPS")
    cls = (
        AutoModelForImageTextToText
        if family in ("idefics3", "gemma4")
        else AutoModelForCausalLM
    )
    b = TorchDecoder.__new__(TorchDecoder)
    b.torch = torch
    b.device = "mps"
    b.tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    b.model = m = (
        cls.from_pretrained(
            root,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            use_safetensors=True,
        )
        .to("mps")
        .eval()
        .requires_grad_(False)
    )
    cfg = m.config.get_text_config()
    b.layers = (
        m.model.text_model
        if family == "idefics3"
        else m.model.language_model if family == "gemma4" else m.model
    ).layers
    b.depth = len(b.layers)
    b.width = cfg.hidden_size
    b.context = min(4096, cfg.max_position_embeddings)
    b.kind = "hf/" + m.config.model_type
    b.dtype = "bf16"
    params = inspect.signature(m.forward).parameters
    b.cache_key = "cache" if "cache" in params else "past_key_values"
    b.kw = {"logits_to_keep": 1} if "logits_to_keep" in params else {}
    b.eos = set(np.atleast_1d(m.generation_config.eos_token_id).tolist())
    b.fingerprint = identity(
        [
            root / "config.json",
            root / "tokenizer.json",
            *sorted(root.glob("*.safetensors")),
        ]
    )
    return b


def text_agent(folder, *, backend):
    """Open an experimental local text path. Only call reflect on this runtime."""
    root = Path(folder).expanduser().resolve()
    if backend not in ("text-mlx", "text-hf"):
        raise ValueError("Choose text-mlx or text-hf")
    cfg = json.loads((root / "config.json").read_text())
    files = list(root.glob("*.safetensors"))
    if (
        not files
        or sum(f.stat().st_size for f in files) > 20 * 10**9
        or (root / "adapter_config.json").exists()
    ):
        raise ValueError("Expected a standalone local checkpoint up to 20 GB")
    if backend == "text-mlx" and {f.name for f in files} != {"model.safetensors"}:
        raise ValueError("Expected one model.safetensors file")
    b = (_apple if backend == "text-mlx" else _torch)(root, cfg)
    return Runtime(Session(b), own=True)
