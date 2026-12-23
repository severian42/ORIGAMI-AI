"""Frozen, session-owned decoders. No remote Python or pickled weights."""

from pathlib import Path
from hashlib import sha256
import json, inspect
import numpy as np
from ..integrated.runtime import digest
from .sensitivity import Replacement

HF_FAMILIES = ("llama", "qwen2", "qwen3", "mistral")
ALIASES = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M",
    "smollm2": "HuggingFaceTB/SmolLM2-360M",
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "qwen3": "Qwen/Qwen3-1.7B",
}


def resolve_hf(model, download, revision):
    folder = Path(model).expanduser()
    if folder.is_dir():
        if revision is not None:
            raise ValueError("Revision applies only to Hub IDs")
        return folder.resolve()
    from huggingface_hub import snapshot_download

    repo = ALIASES.get(str(model), str(model))
    try:
        return Path(
            snapshot_download(
                repo_id=repo,
                local_files_only=not download,
                revision=revision,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "tokenizer*",
                    "vocab.*",
                    "merges.txt",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "model*.safetensors",
                    "model.safetensors.index.json",
                ],
            )
        )
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(
            "Provide a local safetensors directory or cached Hugging Face ID. Set download=True only to explicitly fetch a public model."
        ) from exc


def identity(paths):
    return sha256("".join(digest(p) for p in paths).encode()).hexdigest()


def select_device(torch, requested):
    if requested == "auto":
        return (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError("Choose auto, cpu, mps or cuda")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable, try device="cpu"')
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable, try device="cpu"')
    return requested


class TorchDecoder:
    def __init__(self, model, device, download, revision, limit):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        root = resolve_hf(model, download, revision)
        cfg = json.loads((root / "config.json").read_text())
        family = cfg["model_type"]
        if (root / "adapter_config.json").exists():
            raise ValueError("Use a standalone base checkpoint without an adapter")
        if family == "lfm3_omni":
            raise ValueError(
                "LFM3-Omni requires the Apple text backend. Install origami-local[apple] and select --backend mlx."
            )
        if family not in HF_FAMILIES or cfg.get("quantization_config"):
            raise ValueError(
                f"Unsupported HF checkpoint {family}. Use dense safetensors from {HF_FAMILIES}."
            )
        self.device = select_device(torch, device)
        index = root / "model.safetensors.index.json"
        weights = [root / "model.safetensors"]
        if not weights[0].exists() and index.is_file():
            names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            if not names or any(
                Path(n).name != n or not n.endswith(".safetensors") for n in names
            ):
                raise ValueError("Invalid shard names")
            weights = [root / n for n in names]
        if not all(p.is_file() for p in weights):
            raise FileNotFoundError(
                "Missing safetensors weights. Complete the local checkpoint before loading."
            )
        size = sum(p.stat().st_size for p in weights)
        if size * (2 if self.device == "cpu" else 1) > limit:
            raise MemoryError(
                "Estimated weight storage exceeds max_weight_gb. Choose a smaller model."
            )
        self.kind = "hf/" + family
        self.width = cfg["hidden_size"]
        self.context = min(4096, cfg.get("max_position_embeddings", 2048))
        # A family-specific tokenizer can overwrite a saved generic tokenizer's
        # pre-tokenizer. Honor the serialized generic class when declared.
        tok_cls = AutoTokenizer
        meta = root / "tokenizer_config.json"
        if meta.is_file() and json.loads(meta.read_text()).get("tokenizer_class") in (
            "PreTrainedTokenizerFast",
            "TokenizersBackend",
        ):
            from transformers import PreTrainedTokenizerFast

            tok_cls = PreTrainedTokenizerFast
        self.tokenizer = tok_cls.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        self.fingerprint = identity(
            sorted(root.glob("*.json"))
            + sorted(root.glob("*.txt"))
            + sorted(root.glob("*.model"))
            + weights
        )
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        if self.device == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        self.dtype = str(dtype)
        # A valid container can omit tensors. Transformers may replace them
        # with random values, invalidating any cross-session file identity.
        from safetensors import safe_open

        stored = {}
        for file in weights:
            with safe_open(str(file), framework="pt", device="cpu") as archive:
                for key in archive.keys():
                    if key in stored:
                        raise ValueError("Duplicate checkpoint tensor " + key)
                    stored[key] = file.name
        if len(weights) > 1 or weights[0].name != "model.safetensors":
            if stored != json.loads(index.read_text())["weight_map"]:
                raise ValueError("Incomplete checkpoint or inconsistent shard index")
        model, info = AutoModelForCausalLM.from_pretrained(
            root,
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            output_loading_info=True,
        )
        # Check actual parameters too. Legitimate tied aliases share an object.
        # Non-persistent buffers vary across Transformers versions.
        groups = {}
        for name, param in model.named_parameters(remove_duplicate=False):
            groups.setdefault(id(param), set()).add(name)
        missing = set(info.get("missing_keys", ()))
        for names in groups.values():
            if names.isdisjoint(stored):
                missing.update(names)
            elif len(names) > 1:
                missing.difference_update(names - stored.keys())
        # Some versions leave the embedding on the meta device when a
        # tied checkpoint stores only lm_head.weight. Never publish that model.
        missing.update(
            name for name, param in model.named_parameters() if param.is_meta
        )
        if missing or info.get("mismatched_keys") or info.get("error_msgs"):
            raise ValueError(
                "Incomplete checkpoint. Cannot reuse a model identity with missing "
                "or incompatible tensors. " + ", ".join(sorted(missing)[:5])
            )
        self.model = model.to(self.device).eval().requires_grad_(False)
        self._bind()

    @classmethod
    def borrowed(cls, model, tokenizer):
        """A caller-owned Transformers causal LM. Keep weights and placement untouched."""
        import torch, uuid

        if not isinstance(model, torch.nn.Module) or any(
            m.training for m in model.modules()
        ):
            raise ValueError(
                "Supply a single-device PyTorch causal decoder in eval mode"
            )
        cfg = model.config
        if cfg.model_type not in HF_FAMILIES or getattr(
            cfg, "quantization_config", None
        ):
            raise ValueError("Unsupported model family or quantization")
        if (
            len({p.device for p in model.parameters()}) != 1
            or not hasattr(model, "model")
            or not hasattr(model.model, "layers")
        ):
            raise ValueError(
                "Supply an unsharded Transformers decoder with native layers"
            )
        self = cls.__new__(cls)
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        param = next(model.parameters())
        if param.device.type not in ("cpu", "mps", "cuda"):
            raise ValueError("Unsupported device")
        self.device = str(param.device)
        self.kind = "hf/" + cfg.model_type
        self.dtype = str(param.dtype)
        self.width = cfg.hidden_size
        self.context = min(4096, cfg.max_position_embeddings)
        # Never infer checkpoint identity from shape. Borrowed transforms are session-bound.
        self.fingerprint = uuid.uuid4().hex
        self._bind()
        return self

    def _bind(self):
        self.layers = self.model.model.layers
        self.depth = len(self.layers)
        cache_key = (
            "cache"
            if "cache" in inspect.signature(self.model.forward).parameters
            else "past_key_values"
        )
        self.cache_key = cache_key
        self.kw = (
            {"logits_to_keep": 1}
            if "logits_to_keep" in inspect.signature(self.model.forward).parameters
            else {}
        )
        eos = self.model.generation_config.eos_token_id
        self.eos = set(np.atleast_1d(eos).tolist())
        if self.tokenizer.eos_token_id is not None:
            self.eos.add(self.tokenizer.eos_token_id)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def project(self, state):
        torch = self.torch
        head = self.model.get_output_embeddings()
        with torch.inference_mode():
            x = torch.as_tensor(state, device=self.device, dtype=head.weight.dtype)
            return head(x[None, None, :])[0, 0].float().cpu().numpy()

    def run(self, ids, depths, edit, steps, *, flow=None, readout=None, positions=None):
        """Observe actual block outputs. Only prefill sees the hook. Every call owns its KV state."""
        torch = self.torch
        seen = {}
        handles = []
        first_pass = True

        def hook(idx):
            def apply(module, args, out):
                h = out[0] if isinstance(out, tuple) else out
                if flow is not None and idx in depths:
                    flow.observe(idx, h[0, -1].float().clone())
                if not first_pass:
                    return None
                if idx in depths:
                    # Last position for causal transfer, unit-token pooling for similarity.
                    x = h[0].float()
                    seen[idx] = (
                        x[list(positions)]
                        if positions is not None
                        else torch.stack(
                            [x[-1], torch.nn.functional.normalize(x, dim=-1).mean(0)]
                        )
                    )
                if edit is None or idx != edit[0]:
                    return None
                if isinstance(edit[1], Replacement):
                    changed = h.clone()
                    changed[0, -1] = torch.as_tensor(
                        edit[1].value, device=h.device, dtype=h.dtype
                    )
                    return (changed, *out[1:]) if isinstance(out, tuple) else changed
                old = h[:, -1:, :].float()
                delta = torch.as_tensor(edit[1], device=h.device, dtype=torch.float32)
                new = old + old.norm(dim=-1, keepdim=True) * delta
                new = torch.nn.functional.normalize(new, dim=-1) * old.norm(
                    dim=-1, keepdim=True
                )
                changed = torch.cat([h[:, :-1], new.to(h.dtype)], dim=1)
                return (changed, *out[1:]) if isinstance(out, tuple) else changed

            return apply

        with torch.inference_mode():
            prefix = flow.torch_start(self, ids) if flow is not None else {}
            if prefix:
                ids = ids[flow.cut :]
            try:
                for i in set(depths) | ({edit[0]} if edit is not None else set()):
                    handles.append(self.layers[i - 1].register_forward_hook(hook(i)))
                if readout is not None:

                    def control_head(module, args):
                        if not first_pass:
                            return None
                        h = args[0]
                        value = readout(h[0, -1].float().cpu().numpy().copy())
                        if value is None:
                            return None
                        updated = h.clone()
                        updated[0, -1] = torch.as_tensor(
                            value, device=h.device, dtype=h.dtype
                        )
                        return (updated, *args[1:])

                    handles.append(
                        self.model.get_output_embeddings().register_forward_pre_hook(
                            control_head
                        )
                    )
                out = self.model(
                    input_ids=torch.tensor([ids], device=self.device),
                    use_cache=steps > 1 or bool(prefix),
                    **prefix,
                    **self.kw,
                )
                first_pass = False
                if set(seen) != set(depths):
                    raise RuntimeError("Requested hidden layers were not observed")
                first = out.logits[0, -1].float().cpu().numpy()
                tokens = []
                for i in range(steps):
                    logits = out.logits[0, -1]
                    if not bool(torch.isfinite(logits).all().item()):
                        raise ArithmeticError("Non-finite decoder logits")
                    if flow is not None and flow.cut:
                        pair = torch.topk(logits.float(), 2).values
                        flow.margin = min(
                            flow.margin, float((pair[0] - pair[1]).item())
                        )
                    k = int(logits.argmax().item())
                    tokens.append(k)
                    if (
                        flow is not None
                        and hasattr(flow, "step")
                        and flow.step(self, tokens, logits.float().cpu().numpy())
                    ):
                        break
                    if k in self.eos or i + 1 == steps:
                        break
                    out = self.model(
                        input_ids=torch.tensor([[k]], device=self.device),
                        **{self.cache_key: getattr(out, self.cache_key)},
                        use_cache=True,
                        **self.kw,
                    )
            finally:
                for handle in handles:
                    handle.remove()
            return {k: v.cpu().numpy() for k, v in seen.items()}, first, tokens


class AppleDecoder:
    def __init__(self, model, limit):
        from ..integrated.runtime import MLX

        if str(model) in ALIASES:
            model = resolve_hf(model, False, None)
        root = Path(model).expanduser()
        cfg = (
            json.loads((root / "config.json").read_text())
            if (root / "config.json").is_file()
            else {}
        )
        tower = cfg.get("text_config") if cfg.get("model_type") == "lfm3_omni" else cfg
        if not isinstance(tower, dict):
            raise ValueError(
                "Expected a valid LFM3-Omni text_config. Use the full folder with --backend mlx."
            )
        ctx = tower.get("max_position_embeddings", 512)
        if type(ctx) is not int or ctx < 8:
            raise ValueError("Missing or invalid model context length")
        self.engine = e = MLX(
            model,
            memory_limit=f"{max(1,(int(limit)+10**9-1)//10**9)}GB",
            max_length=min(512, ctx),
            weight_bytes=limit,
        )
        self.device = "mlx"
        self.kind = "mlx/" + e.kind
        self.fingerprint = e.fingerprint
        self.layers = e.net.layers
        self.depth = len(self.layers)
        self.width = e.cfg["hidden_size"]
        self.context = min(4096, e.cfg["max_position_embeddings"])
        self.decode = e.tok.decode
        self.eos = e.eos
        self.dtype = "mlx-native"
        self.bos = (
            []
            if e.kind in ("llama", "mistral", "qwen2", "qwen3")
            else e.encode(
                "<|begin_of_text|>" if e.kind == "smollm3" else "<|startoftext|>"
            )
        )

    def encode(self, text):
        return self.bos + self.engine.encode(text)

    def project(self, state):
        e = self.engine
        mx = e.mx
        embed = e.net.model.embed_tokens
        dtype = embed(mx.array([[0]])).dtype
        y = e.project(mx.array(state[None, :], dtype=dtype))[0].astype(mx.float32)
        e.sync(y)
        return np.asarray(y)

    def run(self, ids, depths, edit, steps, *, flow=None, readout=None, positions=None):
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        from mlx_lm.models.cache import make_prompt_cache

        e = self.engine
        mx = e.mx
        model = e.net
        cache = (
            make_prompt_cache(model)
            if steps > 1 or (flow is not None and flow.cut)
            else [None] * self.depth
        )
        if flow is not None and flow.cut:
            flow.mlx_start(self, ids, cache)
            ids = ids[flow.cut :]
        seen = {}

        def forward(tokens, first):
            h = model.model.embed_tokens(mx.array([tokens]))
            for i, (layer, c) in enumerate(zip(self.layers, cache, strict=True), 1):
                if e.kind in ("lfm2", "lfm3"):
                    if layer.is_attention_layer:
                        window = (
                            model.config.sliding_window
                            if e.kind == "lfm3"
                            and layer.layer_type == "sliding_attention"
                            else None
                        )
                        mask = create_attention_mask(h, c, window_size=window)
                    else:
                        mask = create_ssm_mask(h, c)
                else:
                    mask = create_attention_mask(h, c)
                h = layer(h, mask, cache=c)
                if flow is not None and i in depths:
                    flow.observe(i, h[0, -1].astype(mx.float32))
                if first and i in depths:
                    x = h[0].astype(mx.float32)
                    seen[i] = (
                        x[mx.array(positions)]
                        if positions is not None
                        else mx.stack(
                            [
                                x[-1],
                                (
                                    x
                                    * mx.rsqrt(
                                        mx.sum(x * x, axis=-1, keepdims=True) + 1e-12
                                    )
                                ).mean(0),
                            ]
                        )
                    )
                if first and edit is not None and i == edit[0]:
                    if isinstance(edit[1], Replacement):
                        value = mx.array(edit[1].value, dtype=h.dtype).reshape(1, 1, -1)
                        h = mx.concatenate([h[:, :-1], value], axis=1)
                        continue
                    x = h[:, -1:].astype(mx.float32)
                    length = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-12)
                    z = x + length * mx.array(edit[1], dtype=mx.float32)
                    z = z * (
                        length * mx.rsqrt(mx.sum(z * z, axis=-1, keepdims=True) + 1e-12)
                    )
                    h = mx.concatenate([h[:, :-1], z.astype(h.dtype)], axis=1)
            norm = (
                model.model.norm
                if e.kind in ("smollm3", "llama", "mistral", "qwen2", "qwen3")
                else model.model.embedding_norm
            )
            last = norm(h[:, -1])
            if first and readout is not None:
                value = readout(np.asarray(last[0].astype(mx.float32)).copy())
                if value is not None:
                    last = mx.array(value[None, :], dtype=last.dtype)
            return e.project(last)[0].astype(mx.float32)

        z = forward(ids, True)
        e.sync(z, *seen.values())
        first = np.array(z)
        tokens = []
        for i in range(steps):
            if not bool(mx.all(mx.isfinite(z)).item()):
                raise ArithmeticError("Non-finite decoder logits")
            if flow is not None and flow.cut:
                pair = mx.topk(z, 2)
                flow.margin = min(flow.margin, float(mx.abs(pair[0] - pair[1]).item()))
            k = int(mx.argmax(z).item())
            tokens.append(k)
            if (
                flow is not None
                and hasattr(flow, "step")
                and flow.step(self, tokens, np.asarray(z))
            ):
                break
            if k in self.eos or i + 1 == steps:
                break
            z = forward([k], False)
            e.sync(z)
        return {k: np.asarray(v) for k, v in seen.items()}, first, tokens
