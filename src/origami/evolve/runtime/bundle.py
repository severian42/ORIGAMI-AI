"""Minimal serving snapshots. Exclude teaching data and rejected branches."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from ..artifacts import write_once
from ..job import _open, _name, _writer
from ..job_io import check_prompts
from . import ledger

FIELDS = ("method", "identifier", "adapter", "receipt")
SCHEMA = "origami.skills/1"


def export(root, destination):
    """Return the manifest digest. Retain this value outside the bundle."""
    destination = Path(destination)
    with _writer(root):
        state, entries = ledger.load(root)
        if not state["active"]:
            raise ValueError("No active verified skills")
        destination.mkdir(mode=0o700, parents=True, exist_ok=False)
        routes = {}
        for name, key in state["active"].items():
            event = entries[key]
            code = event["adapter"]
            suffix = ledger.suffix(event)
            content = ledger.checked(root, code, suffix).read_bytes()
            if ledger.store(destination, content, suffix) != code:
                raise ValueError("Changed skill during export")
            routes[name] = {field: event[field] for field in FIELDS}
        # A partial copy cannot be opened before the final manifest exists.
        manifest = dict(schema=SCHEMA, receiver=state["binding"], routes=routes)
        path = destination / "manifest.json"
        write_once(path, json.dumps(manifest, allow_nan=False, sort_keys=True).encode())
        return ledger.digest(path)


@contextmanager
def open_bundle(model, directory, *, sha256):
    """Open a trusted immutable snapshot. Validate every route before inference."""
    root = Path(directory)
    path = root / "manifest.json"
    if root.is_symlink() or ledger.digest(path) != sha256:
        raise ValueError("Unexpected skill bundle digest")
    manifest = json.loads(path.read_text(encoding="utf8"))
    if manifest.get("schema") != SCHEMA or not manifest.get("routes"):
        raise ValueError("Unknown skill bundle")
    for name, entry in manifest["routes"].items():
        if not _name(name) or set(entry) != set(FIELDS):
            raise ValueError("Invalid route")
        ledger.checked(root, entry["adapter"], ledger.suffix(entry))
    binding = manifest["receiver"]
    with _open(str(model), binding["backend"], binding["settings"]) as net:
        if net.profile != binding["base"]:
            raise ValueError("Wrong base model")

        opened = True

        def answer(skill, prompts):
            if not opened:
                raise RuntimeError("Serving session closed")
            check_prompts(prompts)
            if skill not in manifest["routes"]:
                raise ValueError("Unapproved skill")
            return ledger.predict(root, net, manifest["routes"][skill], prompts)

        try:
            yield answer
        finally:
            opened = False
