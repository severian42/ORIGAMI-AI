"""Offline MLX execution. No model repository code or remote tokenizer loading."""

from pathlib import Path
from types import SimpleNamespace
import hashlib, json, re, time
import numpy as np


def resolve(name):
    home = Path.home()
    root = Path(name).expanduser()
    if root.is_dir():
        return root.resolve()
    short = str(name).casefold()
    if short in ("smol", "smollm3-3b", "huggingfacetb/smollm3-3b"):
        repo = home / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B"
        ref = repo / "refs/main"
        items = [
            p for p in (repo / "snapshots").glob("*") if (p / "config.json").exists()
        ]
        if ref.is_file():
            root = repo / "snapshots" / ref.read_text().strip()
            if root in items:
                return root
        if len(items) == 1:
            return items[0]
    if short in ("lfm", "lfm3", "lfm3-1.7b-mlx-8bit", "liquidai/lfm3-1.7b-mlx-8bit"):
        root = home / ".lmstudio/models/LiquidAI/LFM3-1.7B-MLX-8bit"
        if root.is_dir():
            return root
    raise FileNotFoundError(f"Specify an unambiguous local model directory for {name}")


def byte_limit(value):
    m = re.fullmatch(r"(\d+)(?:GB|GiB)", str(value), re.I)
    if m and int(m[1]) >= 1:
        return int(m[1]) * (1024**3 if "i" in str(value).lower() else 10**9)
    raise ValueError("memory_limit must be a positive integer followed by GB or GiB")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class MLX:
    def __init__(
        self,
        name,
        *,
        memory_limit="24GB",
        max_length=2048,
        batch_size=12,
        weight_bytes=None,
    ):
        from tokenizers import Tokenizer
        import mlx.core as mx
        import mlx.nn as nn

        start = time.perf_counter()
        self.mx, self.nn = mx, nn
        if not mx.metal.is_available():
            raise RuntimeError(
                "Metal is unavailable. Run MLX on an Apple Silicon Mac with GPU access."
            )
        self.limit = byte_limit(memory_limit)
        self._initial_bytes = mx.get_active_memory()
        if weight_bytes is not None:
            self.limit = min(self.limit, weight_bytes)
        self.root = resolve(name)
        self.cfg = cfg = json.loads((self.root / "config.json").read_text())
        self.omni = cfg["model_type"] == "lfm3_omni"
        if self.omni:
            text = cfg.get("text_config")
            if not isinstance(text, dict) or text.get("model_type") != "lfm3":
                raise ValueError("Expected an LFM3 text tower")
            self.cfg = cfg = {
                **text,
                **{
                    k: cfg[k]
                    for k in ("quantization", "quantization_config")
                    if k in cfg
                },
            }
        self.kind = cfg["model_type"]
        if (
            not cfg.get("max_position_embeddings")
            or not cfg.get("vocab_size")
            or cfg.get("eos_token_id") is None
        ):
            raise ValueError(
                f"Incomplete {self.kind} text configuration. Check context, vocabulary and EOS token."
            )
        self.batch = batch_size
        self.max_length = max_length
        if not (
            1 <= batch_size <= 128 and 8 <= max_length <= cfg["max_position_embeddings"]
        ):
            raise ValueError("Invalid batch size or context limit")
        self.files = sorted(self.root.glob("model-*.safetensors")) or [
            self.root / "model.safetensors"
        ]
        if sum(p.stat().st_size for p in self.files) > self.limit:
            raise MemoryError("Checkpoint alone exceeds memory budget")
        if (self.root / "adapter_config.json").exists():
            raise ValueError("Use a standalone base checkpoint")
        if self.kind in ("llama", "mistral", "qwen2", "qwen3"):
            if (
                "quantization" in cfg
                or cfg.get("quantization_config")
                or cfg.get("rope_interleaved")
                or cfg.get("use_sliding_window")
                or cfg.get("use_mrope")
                or cfg.get("hidden_act", "silu") != "silu"
                or any(t != "full_attention" for t in cfg.get("layer_types") or [])
            ):
                raise ValueError("Use a dense standard full-attention decoder")
            if self.kind == "qwen2":
                from mlx_lm.models.qwen2 import Model, ModelArgs
            elif self.kind == "qwen3":
                from mlx_lm.models.qwen3 import Model, ModelArgs
            else:
                from mlx_lm.models.llama import Model, ModelArgs

                if (
                    self.kind == "mistral"
                    and cfg.get("sliding_window")
                    and cfg["sliding_window"] < 4096
                ):
                    raise ValueError(
                        "Use Mistral with an attention window of at least 4096"
                    )
            # Transformers 5 nests RoPE settings. Silently using architecture
            # defaults changes Qwen attention even when the weights match.
            args = {"tie_word_embeddings": False, **cfg}
            rope = cfg.get("rope_parameters")
            if rope is not None:
                if not isinstance(rope, dict) or "rope_theta" not in rope:
                    raise ValueError("Unsupported per-layer RoPE configuration")
                args["rope_theta"] = rope["rope_theta"]
                if rope.get("rope_type", "default") != "default":
                    args["rope_scaling"] = rope
            net = Model(ModelArgs.from_dict(args))
            weights = net.sanitize(
                {k: v for f in self.files for k, v in mx.load(str(f)).items()}
            )
        elif self.kind == "smollm3":
            from mlx_lm.models.smollm3 import Model, ModelArgs

            if "quantization" in cfg:
                raise ValueError("Use the dense SmolLM3 checkpoint")
            net = Model(ModelArgs.from_dict(cfg))
            weights = {}
            for f in self.files:
                weights.update(mx.load(str(f)))
            weights = net.sanitize(weights)
        elif self.kind == "lfm3":
            from .lfm3 import LanguageModel

            net = LanguageModel(SimpleNamespace(**cfg))
            weights = {
                k.removeprefix("language_model."): v
                for f in self.files
                for k, v in mx.load(str(f)).items()
                if not self.omni or k.startswith("language_model.")
            }
            if "quantization" in cfg:
                nn.quantize(
                    net,
                    **cfg["quantization"],
                    class_predicate=lambda path, module: path + ".scales" in weights,
                )
        else:
            raise ValueError(
                "Unsupported MLX layout. See docs/APPLE.md for compatible dense models and LFM3 text checkpoints."
            )
        net.load_weights(list(weights.items()), strict=True)
        net.freeze()
        net.eval()
        self.net = net
        self.sync(net.parameters())
        self.tok = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self.letters = []
        for c in "ABCDEFGH":
            ids = self.encode(" " + c)
            if len(ids) != 1:
                raise ValueError("Choice labels need single-token encodings")
            self.letters.append(ids[0])
        self.eos = set(np.atleast_1d(cfg["eos_token_id"]).tolist())
        self.setup = time.perf_counter() - start
        self._fingerprint = None
        self.adapter = None

    @property
    def fingerprint(self):
        if self._fingerprint is None:
            self._fingerprint = hashlib.sha256(
                "".join(
                    digest(p)
                    for p in [
                        self.root / "config.json",
                        self.root / "tokenizer.json",
                        *self.files,
                    ]
                ).encode()
            ).hexdigest()
        return self._fingerprint

    def sync(self, *args):
        self.mx.eval(*args)
        if (
            self.mx.get_active_memory() - getattr(self, "_initial_bytes", 0)
            > self.limit
        ):
            raise MemoryError(
                "MLX active allocation exceeds guard. Reduce batch size or context."
            )

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def project(self, h):
        return (
            self.net.lm_head(h)
            if hasattr(self.net, "lm_head")
            else self.net.model.embed_tokens.as_linear(h)
        )

    def logits(self, x, at):
        h = self.net.model(x)[self.mx.arange(x.shape[0]), at]
        return self.project(h).astype(self.mx.float32), h

    def scores(self, strings):
        start = time.perf_counter()
        mx = self.mx
        xs = [self.encode(s) for s in strings]
        if not xs or min(map(len, xs)) < 1 or max(map(len, xs)) > self.max_length:
            raise ValueError(
                "Empty prompt or context limit exceeded. Shorten the inputs or raise max_length."
            )
        order = sorted(range(len(xs)), key=lambda i: len(xs[i]))
        out = np.empty((len(xs), len(self.letters)))
        hidden = np.empty((len(xs), self.cfg["hidden_size"]), np.float32)
        padded = 0
        while order:
            take = min(self.batch, len(order))
            while take > 1 and take * len(xs[order[take - 1]]) > 4096:
                take -= 1
            ids, order = order[:take], order[take:]
            lengths = [len(xs[i]) for i in ids]
            width = max(lengths)
            padded += width * len(ids)
            x = mx.array([xs[i] + [0] * (width - len(xs[i])) for i in ids])
            z, h = self.logits(x, mx.array(lengths) - 1)
            z = z[:, mx.array(self.letters)]
            self.sync(z, h)
            out[ids] = np.asarray(z)
            hidden[ids] = np.asarray(h.astype(mx.float32))
        if not np.isfinite(out).all() or not np.isfinite(hidden).all():
            raise FloatingPointError("Non-finite readout")
        return (
            out,
            hidden,
            dict(
                seconds=time.perf_counter() - start,
                positions=sum(map(len, xs)),
                padded=padded,
                passes=len(xs),
            ),
        )

    def complete(self, prompt, max_tokens=64):
        from mlx_lm.models.cache import make_prompt_cache

        start = time.perf_counter()
        mx = self.mx
        ids = self.encode(prompt)
        if not ids or max_tokens < 1 or len(ids) + max_tokens > self.max_length:
            raise ValueError("Empty input or prompt plus max_tokens exceeds max_length")
        x = mx.array([ids])
        cache = make_prompt_cache(self.net)
        out = []
        logp = []
        for _ in range(max_tokens):
            h = self.net.model(x, cache=cache)[:, -1]
            z = self.project(h).astype(mx.float32)
            j = mx.argmax(z, axis=-1)
            score = mx.max(z) - mx.logsumexp(z)
            self.sync(j, score)
            logp.append(float(score.item()))
            if j.item() in self.eos:
                break
            out.append(j.item())
            x = j[:, None]
        return dict(
            text=self.tok.decode(out),
            prompt_tokens=len(ids),
            generated=len(logp),
            seconds=time.perf_counter() - start,
            logprobs=logp,
        )

    def attach(self, rank, layers, seed):
        from mlx_lm.tuner.lora import LoRALinear

        if self.adapter is not None:
            raise ValueError("Detach the current adapter before starting a new fit")
        candidates = [
            i for i, l in enumerate(self.net.layers) if hasattr(l, "self_attn")
        ]
        if not 1 <= layers <= len(candidates) or not 1 <= rank <= 128:
            raise ValueError("Invalid attention layer count or rank")
        self.mx.random.seed(seed)
        for i in candidates[-layers:]:
            layer = self.net.layers[i].self_attn
            for name in ("q_proj", "v_proj"):
                setattr(
                    layer,
                    name,
                    LoRALinear.from_base(getattr(layer, name), r=rank, scale=8.0),
                )
        self.adapter = dict(rank=rank, layers=layers, seed=seed)
        self.sync(self.net.trainable_parameters())

    def detach(self):
        from mlx_lm.tuner.lora import LoRALinear

        for block in self.net.layers:
            if hasattr(block, "self_attn"):
                for name in ("q_proj", "v_proj"):
                    v = getattr(block.self_attn, name)
                    if isinstance(v, LoRALinear):
                        setattr(block.self_attn, name, v.linear)
        self.adapter = None
        self.net.freeze()
        self.net.eval()

    def snapshot(self):
        from mlx.utils import tree_flatten

        return dict(tree_flatten(self.net.trainable_parameters()))

    def restore(self, weights):
        expected = self.snapshot()
        if set(expected) != set(weights) or any(
            expected[k].shape != v.shape for k, v in weights.items()
        ):
            raise ValueError("Incompatible adapter")
        self.net.load_weights(list(weights.items()), strict=False)
        self.net.eval()
        self.sync(self.net.trainable_parameters())

    def load(self, path):
        path = Path(path)
        meta = json.loads((path / "adapter.json").read_text())
        f = path / "weights.safetensors"
        if meta["base"] != self.fingerprint or digest(f) != meta["sha256"]:
            raise ValueError("Base or adapter hash mismatch")
        self.attach(**meta["config"])
        try:
            self.restore(self.mx.load(str(f)))
        except Exception:
            self.detach()
            raise
