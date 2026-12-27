"""Explicit local research export. The Evolve projection is rounded once to BF16."""

from __future__ import annotations
from hashlib import sha256
import json, os, re, tempfile
from pathlib import Path
from .nexus_export import _region, _copy
from .nexus import _file


def merge_research(n, destination, record):
    root = n.base.root
    dest = Path(destination).expanduser()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(root):
        raise FileExistsError("Use a new directory outside the input model")
    index = "model.safetensors.index.json"
    names = json.loads((root / index).read_text())["weight_map"]
    shards = set(names.values())
    if shards != {p.name for p in n.base.files} or not all(
        re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", k) for k in shards
    ):
        raise ValueError("Expected indexed, unquantized shards")
    profile = sha256(
        "".join(
            _file(p)
            for p in [root / "config.json", root / "tokenizer.json", *n.base.files]
        ).encode()
    ).hexdigest()
    if profile != n.profile:
        raise ValueError("Model changed after opening")
    dest.parent.mkdir(parents=True, exist_ok=True)
    mx = n.mx
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "checkpoint"
        folder.mkdir(mode=0o700)
        for filename in (
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "merges.txt",
            "vocab.json",
            index,
            *sorted(shards),
        ):
            if (root / filename).is_file():
                _copy(root / filename, folder / filename)
        intervals = {}
        for block, layer in n.fold.blocks.items():
            key = f"model.layers.{block}.weight"
            file = names[key]
            w = layer.base.weight
            if w.dtype != mx.bfloat16:
                raise ValueError("Export requires BF16")
            tensor = (w.astype(mx.float32) + 2 * (layer.B @ layer.A)).astype(w.dtype)
            if not mx.isfinite(tensor).all().item():
                raise FloatingPointError("Non-finite merge")
            pos, size = _region(folder / file, key, w.shape)
            if any(
                old["shard"] == file
                and max(pos, old["start"]) < min(pos + size, old["end"])
                for old in intervals.values()
            ):
                raise ValueError("Overlapping weights")
            payload = Path(temp) / "tensor.safetensors"
            mx.save_safetensors(str(payload), {key: tensor})
            p, count = _region(payload, key, w.shape)
            with payload.open("rb") as source:
                source.seek(p)
                data = source.read(count)
            if count != size or len(data) != size:
                raise ValueError("Truncated tensor")
            with (folder / file).open("r+b") as target:
                target.seek(pos)
                target.write(data)
                target.flush()
                os.fsync(target.fileno())
                target.seek(pos)
                if target.read(size) != data:
                    raise OSError("Failed model readback")
            intervals[key] = dict(
                shard=file, start=pos, end=pos + size, sha256=sha256(data).hexdigest()
            )
        manifest = dict(
            schema="origami.homeostasis.export/1",
            research_only=True,
            base=n.profile,
            trajectory=record,
            changes=intervals,
            files={p.name: _file(p) for p in folder.iterdir()},
        )
        (folder / "homeostasis.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2)
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)
    return manifest
