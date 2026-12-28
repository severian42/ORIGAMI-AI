"""Minimal serving snapshots. Exclude teaching data and rejected branches."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from ..artifacts import write_once
from ..job import _open, _name, _writer
from ..job_io import check_prompts
from . import ledger, reporting

FIELDS = ("method", "identifier", "adapter", "receipt")
SCHEMA = "origami.skills/1"


def export(root, destination, *, required=None, expected=None, subset=False):
    """Return the manifest digest. Retain this value outside the bundle."""
    destination = Path(destination)
    with _writer(root):
        state, entries = ledger.load(root)
        if expected is not None and state["active"] != expected:
            raise ValueError("Active revisions changed after verification")
        reporting.enforce(state["active"], entries, required)
        if not state["active"]:
            raise ValueError("No active verified skills")
        selected = state["active"]
        if subset:
            if required is None:
                raise ValueError("Specify the verified subset")
            selected = {name: selected[name] for name in required}
            ledger.validate_routes({"active": selected}, entries)
        destination.mkdir(mode=0o700, parents=True, exist_ok=False)
        routes = {}
        for name, key in selected.items():
            event = entries[key]
            code = event["adapter"]
            suffix = ledger.suffix(event)
            content = ledger.checked(root, code, suffix).read_bytes()
            if ledger.store(destination, content, suffix) != code:
                raise ValueError("Changed skill during export")
            routes[name] = {field: event[field] for field in FIELDS}
        # A partial copy cannot be opened before the final manifest exists.
        manifest = dict(schema=SCHEMA, receiver=state["binding"], routes=routes)
        if required is not None:
            manifest["required"] = list(required)
        path = destination / "manifest.json"
        write_once(path, json.dumps(manifest, allow_nan=False, sort_keys=True).encode())
        return ledger.digest(path)


@contextmanager
def open_bundle(model, directory, *, sha256, required=None):
    """Open a trusted immutable snapshot. Validate every route before inference."""
    root = Path(directory)
    path = root / "manifest.json"
    if root.is_symlink() or ledger.digest(path) != sha256:
        raise ValueError("Unexpected skill bundle digest")
    manifest = json.loads(path.read_text(encoding="utf8"))
    if manifest.get("schema") != SCHEMA or not manifest.get("routes"):
        raise ValueError("Unknown skill bundle")
    for requested in (manifest.get("required"), required):
        if requested is not None:
            reporting.enforce(manifest["routes"], {}, requested)
    for name, entry in manifest["routes"].items():
        if not _name(name) or set(entry) != set(FIELDS):
            raise ValueError("Invalid route")
        ledger.checked(root, entry["adapter"], ledger.suffix(entry))
    binding = manifest["receiver"]
    with _open(str(model), binding["backend"], binding["settings"]) as net:
        net._runtime_single = True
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
