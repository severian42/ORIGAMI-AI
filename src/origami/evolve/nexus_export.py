"""Materialize a stock SmolLM3 directory, replacing just one BF16 tensor."""

from __future__ import annotations
import json, os, re, shutil, struct, sys, tempfile
from pathlib import Path
from .nexus import _file


def _region(file, key, shape):
    with file.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if not 2 <= size <= 16 * 1024**2:
            raise ValueError("Invalid tensor header")
        t = json.loads(f.read(size))[key]
    start, end = t["data_offsets"]
    if (
        list(shape) != t["shape"]
        or t["dtype"] != "BF16"
        or not all(type(i) == int for i in (start, end))
        or not 0 <= start < end <= file.stat().st_size - 8 - size
        or end - start != 2 * shape[0] * shape[1]
    ):
        raise ValueError("Invalid native tensor")
    return 8 + size + start, end - start


def _copy(source, target):
    """Private clone on APFS when possible, otherwise an independent file."""
    source = source.resolve(strict=True)
    if not source.is_file() or target.exists() or target.is_symlink():
        raise ValueError("Unsafe destination")
    cloned = False
    if sys.platform == "darwin":
        import ctypes

        clonefile = getattr(ctypes.CDLL(None), "clonefile", None)
        if clonefile:
            cloned = clonefile(os.fsencode(source), os.fsencode(target), 0) == 0
    if not cloned:
        if shutil.disk_usage(target.parent).free < source.stat().st_size + 2 * 1024**3:
            raise OSError("Insufficient space to copy weights")
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024**2)
    if source.samefile(target) or target.is_symlink():
        raise ValueError("Aliased model file")
    target.chmod(0o600)


def _replace(source, dest, key, projection, shape):
    """Validate original payload, then write into an independent clone only."""
    offset, length = _region(source, key, shape)
    start, count = _region(projection, key, shape)
    if count != length:
        raise ValueError("Inconsistent storage")
    with projection.open("rb") as f:
        f.seek(start)
        data = f.read(count)
        if len(data) != count:
            raise ValueError("Truncated projection")
    _copy(source, dest)
    with dest.open("r+b") as f:
        f.seek(offset)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        f.seek(offset)
        if f.read(count) != data:
            raise OSError("Wrong projection after export")


def materialize(native, w, destination, journal, research):
    root = native.base.root
    target = Path(destination).expanduser()
    if target.exists() or target.is_symlink() or target.resolve().is_relative_to(root):
        raise FileExistsError("Choose a new directory outside the source model")
    index = "model.safetensors.index.json"
    lookup = json.loads((root / index).read_text())["weight_map"]
    patch = lookup[native.key]
    files = set(lookup.values())
    if files != {p.name for p in native.base.files} or not all(
        re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", f) for f in files
    ):
        raise ValueError("Expected original indexed Hugging Face shards")
    from hashlib import sha256

    signature = sha256(
        "".join(
            _file(p)
            for p in [root / "config.json", root / "tokenizer.json", *native.base.files]
        ).encode()
    ).hexdigest()
    if signature != native.profile:
        raise ValueError("Base changed during training")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as private:
        folder = Path(private) / "model"
        folder.mkdir(mode=0o700)
        replacement = Path(private) / "weights.safetensors"
        native.mx.save_safetensors(str(replacement), {native.key: w})
        for f in (
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            index,
        ):
            if (root / f).is_file():
                _copy(root / f, folder / f)
        for f in sorted(files):
            if f == patch:
                _replace(
                    root / f, folder / f, native.key, replacement, native.initial.shape
                )
            else:
                _copy(root / f, folder / f)
        record = dict(
            schema="origami.nexus.export/1",
            base=signature,
            journal=journal,
            research_only=research,
            tensor=native.key,
            files={p.name: _file(p) for p in folder.iterdir()},
        )
        (folder / "nexus.json").write_text(json.dumps(record, indent=2, sort_keys=True))
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        folder.rename(target)
    return record
