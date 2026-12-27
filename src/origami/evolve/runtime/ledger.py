"""Local single-writer ledger. A directory must have a trusted owner."""

from __future__ import annotations

import hashlib
import json
from ..artifacts import write_once
from ..job import _commit, _key, _load, _name


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked artifact")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked(root, code, suffix):
    if (
        not isinstance(code, str)
        or len(code) != 64
        or any(c not in "0123456789abcdef" for c in code)
    ):
        raise ValueError("Invalid artifact key")
    path = root / (code + suffix)
    if digest(path) != code:
        raise ValueError("Changed learning artifact")
    return path


def store(root, blob, suffix):
    code = hashlib.sha256(blob).hexdigest()
    path = root / (code + suffix)
    if not path.exists():
        write_once(path, blob)
    checked(root, code, suffix)
    return code


def append(root, state, event):
    blob = json.dumps(
        event, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    key = store(root, blob, ".json")
    state["records"].append(key)
    if event["approved"]:
        state["active"][event["skill"]] = key
    _commit(root / "runtime.json", state)


def load(root):
    if root.is_symlink() or (root / "runtime.json").is_symlink():
        raise ValueError("Require an unlinked private root")
    state = _load(root / "runtime.json")
    if state["schema"] != "origami.runtime/1" or len(state["records"]) > 256:
        raise ValueError("Invalid learning history")
    entries = {}
    for key in state["records"]:
        e = json.loads(checked(root, key, ".json").read_text(encoding="utf8"))
        if (
            e["binding"] != _key(state["binding"])
            or e["previous"] != list(entries)[-1:]
            or not _name(e["skill"])
            or key in entries
        ):
            raise ValueError("Wrong receiver or record order")
        if e["approved"] != (not e["reasons"]):
            raise ValueError("Inconsistent promotion")
        if e["approved"]:
            checked(root, e["adapter"], suffix(e))
        entries[key] = e
    validate_routes(state, entries)
    return state, entries


def validate_routes(state, entries):
    current = state["active"]
    for name, code in current.items():
        e = entries.get(code)
        if not e or e["skill"] != name or not e["approved"]:
            raise ValueError("Unapproved route")
        if any(k not in current or current[k] != v for k, v in e["depends"].items()):
            raise ValueError("Dependent skill needs its approved parent version")


def mount(root, net, entry):
    path = checked(root, entry["adapter"], ".safetensors")
    if net.fold.load(path, audit_digest=entry["receipt"]) != entry["identifier"]:
        raise ValueError("Adapter failed its receiver check")


def identifiers(skill):
    from ...learning.trainer import normalize

    return sorted(
        {
            _key((k, normalize(r[k])))
            for role in ("teach", "dev", "practice", "test", "probe")
            for r in skill[role]
            for k in ("group", "prompt")
        }
    )


def suffix(entry):
    return {"native": ".safetensors", "receiver": ".npz"}[entry["method"]]


def save_receiver(root, head):
    import io
    import numpy as np

    buf = io.BytesIO()
    np.savez(buf, **head)
    return store(root, buf.getvalue(), ".npz")


def predict(root, net, entry, prompts):
    if entry["method"] == "native":
        from ..episodes import generate

        mount(root, net, entry)
        return generate(net, prompts)
    from .acquisition import readout
    import numpy as np

    with np.load(
        checked(root, entry["adapter"], suffix(entry)), allow_pickle=False
    ) as f:
        head = dict(f)
    return readout(net, head, prompts)
