"""Private evidence format v1. Never load pickle data or follow a user path in a manifest."""

from dataclasses import asdict
from pathlib import Path
import hashlib, json, re, shutil, os
import numpy as np
from .verify import require
from .result import AuditResult
from ..portable.agent import Reflection

LEGACY = "origami.evidence/1"
FORMAT = "origami.evidence/1.1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def store(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def export(r, path):
    report = r.verify()
    root = Path(path)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        record = dict(
            format=LEGACY if r._legacy else FORMAT,
            level=report["level"],
            extra=r._extra,
        )
        if r._evidence:
            meta, arrays, controls = r._evidence
            record["meta"] = meta
            for prefix, group in [("state", arrays), ("control", controls)]:
                for key, val in group.items():
                    require(re.fullmatch("[a-z0-9_]+", key), "array name")
                    with (root / f"{prefix}-{key}.npy").open("xb") as f:
                        np.save(f, val, allow_pickle=False)
        else:
            record["meta"] = dict(result=asdict(r), question=r._question)
        store(root / "record.json", record)
        store(
            root / "manifest.json", {p.name: digest(p) for p in sorted(root.iterdir())}
        )
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root


def load_evidence(path):
    root = Path(path)
    require(not root.is_symlink() and root.is_dir(), "expected evidence directory")
    entries = {}
    total = 0
    for p in root.iterdir():
        require(
            not p.is_symlink() and p.is_file() and len(entries) < 96,
            "unexpected evidence member",
        )
        size = p.stat().st_size
        total += size
        require(
            total <= 512 * 1024**2
            and size <= (8 * 1024**2 if p.suffix == ".json" else 96 * 1024**2),
            "evidence size limit",
        )
        entries[p.name] = p
    require("manifest.json" in entries and "record.json" in entries, "missing evidence")
    manifest = json.loads(entries.pop("manifest.json").read_text(encoding="utf8"))
    require({k: digest(v) for k, v in entries.items()} == manifest, "manifest mismatch")
    data = json.loads(entries.pop("record.json").read_text(encoding="utf8"))
    require(data["format"] in (FORMAT, LEGACY), "unsupported evidence format")
    meta = data["meta"]
    require(
        data["level"] in ("trace", "skipped", "causal"), "unsupported evidence level"
    )
    require((data["level"] == "causal") == ("calls" in meta), "evidence coverage")
    raw = Reflection(**meta["result"])
    arrays, controls = {}, {}
    for name, p in entries.items():
        match = re.fullmatch(r"(state|control)-([a-z0-9_]+)\.npy", name)
        require(match and data["level"] == "causal", "unexpected tensor")
        with p.open("rb") as f:
            require(f.read(6) == b"\x93NUMPY", "expected NPY array")
        a = np.load(p, allow_pickle=False, mmap_mode="r")
        require(
            a.dtype in (np.float32, np.float64)
            and a.ndim in (1, 2)
            and a.nbytes <= p.stat().st_size,
            "unexpected array",
        )
        (arrays if match[1] == "state" else controls)[match[2]] = a
    evidence = (meta, arrays, controls) if data["level"] == "causal" else None
    r = AuditResult.wrap(
        raw,
        legacy=data["format"] == LEGACY,
        question=meta["question"],
        evidence=evidence,
        extra=data["extra"],
    )
    require(r.verify()["level"] == data["level"], "evidence type mismatch")
    return r
