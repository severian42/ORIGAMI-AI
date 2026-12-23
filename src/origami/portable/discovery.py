"""Offline, metadata-only discovery. Do not import a model runtime or run repository code."""

import json
import os
from pathlib import Path
from importlib.util import find_spec
from .backend import HF_FAMILIES


def _metadata(file):
    if not file.is_file() or file.stat().st_size > 2**20:
        return {}
    data = json.loads(file.read_text(encoding="utf8"))
    return data if isinstance(data, dict) else {}


def _inspect(path):
    config = _metadata(path / "config.json")
    family = config.get("model_type")
    if not isinstance(family, str) or (path / "adapter_config.json").exists():
        return
    weight = path / "model.safetensors"
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = set(_metadata(index).get("weight_map", {}).values())
        if not shards or any(
            not isinstance(n, str)
            or Path(n).name != n
            or not n.endswith(".safetensors")
            for n in shards
        ):
            return
        weights = [path / n for n in shards]
    else:
        weights = [weight]
    if not all(f.is_file() and f.stat().st_size for f in weights):
        return
    tokenizer = (path / "tokenizer.json").is_file()
    if not tokenizer and not (path / "tokenizer.model").is_file():
        return
    dense = not config.get("quantization_config") and "quantization" not in config
    backends = []
    if family in HF_FAMILIES and dense:
        backends.append("hf")
    shape = tuple(
        config.get(k)
        for k in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "vocab_size",
            "bos_token_id",
        )
    )
    smol = family == "llama" and shape in (
        (576, 30, 9, 3, 49152, 0),
        (960, 32, 15, 5, 49152, 0),
    )
    if tokenizer and (
        (
            dense
            and family in HF_FAMILIES
            and config.get("hidden_size")
            and not config.get("use_sliding_window")
        )
        or (
            config.get("tie_word_embeddings")
            and (
                family == "lfm3"
                or (
                    family == "lfm3_omni"
                    and isinstance(config.get("text_config"), dict)
                    and config["text_config"].get("model_type") == "lfm3"
                )
                or (dense and (family == "smollm3" or smol))
            )
        )
    ):
        backends.append("mlx")
    if backends:
        name = path.name
        if path.parent.name == "snapshots":
            name = (
                path.parent.parent.name.removeprefix("models--").replace("--", "/")
                + " @ "
                + name[:8]
            )
        return dict(
            name=name,
            path=str(path.absolute()),
            family=family,
            backends=backends,
            weight_bytes=sum(f.stat().st_size for f in weights),
        )


def discover_models(root=None):
    """List candidate checkpoints on disk. A successful load is the definitive test."""
    if root is None:
        home = Path(
            os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")
        ).expanduser()
        cache = Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()
        paths = [
            *cache.glob("models--*/snapshots/*"),
            *(Path.home() / ".lmstudio/models").glob("*/*"),
        ]
    else:
        folder = Path(root).expanduser()
        if not folder.is_dir():
            raise ValueError("Choose an existing checkpoint or parent directory")
        paths = [
            folder,
            *folder.glob("*"),
            *folder.glob("*/*"),
            *folder.glob("models--*/snapshots/*"),
        ]
    installed = installed_backends()
    found = []
    for path in sorted(set(paths)):
        try:
            row = _inspect(path)
        except (ValueError, TypeError, AttributeError, OSError, RecursionError):
            continue
        if row:
            row["installed"] = [b for b in row["backends"] if installed[b]]
            found.append(row)
    return sorted(found, key=lambda r: r["weight_bytes"])


def installed_backends():
    return {
        key: all(find_spec(d) is not None for d in deps)
        for key, deps in {
            "hf": ("torch", "transformers", "safetensors"),
            "mlx": ("mlx", "mlx_lm", "tokenizers"),
        }.items()
    }


def alias_backend(name, available):
    if name in {"smol", "lfm"}:
        return "mlx"
    if name in {"smollm2", "smollm2-135m"} and available["mlx"] and not available["hf"]:
        return "mlx"
    return "hf"


def checkpoint_key(path, backend):
    from hashlib import sha256

    return "local-" + sha256((backend + path).encode()).hexdigest()[:20]


def resolve_checkpoint(key, *, backend):
    """Resolve a Workbench selection in this user's caches. Never download or guess."""
    if backend not in ("hf", "mlx"):
        raise ValueError("Specify the selected backend")
    for item in discover_models():
        if checkpoint_key(item["path"], backend) == key and backend in item["backends"]:
            if backend not in item["installed"]:
                raise ImportError("Install the selected checkpoint backend")
            return item["path"]
    raise FileNotFoundError(
        "Checkpoint selection unavailable. Run origami model discover and select the trusted revision again."
    )
