"""Write-once bundles. Never follow a manifest-provided path."""

import json
import shutil
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from ..integrated.runtime import digest

SCHEMA = "origami.local/2"
BASE = {"profile.json", "session.json"}
EXTRA = {"adapter/adapter.json", "adapter/weights.safetensors"}


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, allow_nan=False, indent=2)


@contextmanager
def staging(out):
    dest = Path(out).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".origami-") as folder:
        root = Path(folder) / "bundle"
        root.mkdir(mode=0o700)
        yield root
        # Reserve destination name exclusively even when another process has just committed.
        dest.mkdir(mode=0o700)
        try:
            for p in root.iterdir():
                if p.name != "manifest.json":
                    p.rename(dest / p.name)
            (root / "manifest.json").rename(dest / "manifest.json")
        except BaseException:
            # A partial destination never has a valid commit marker.
            raise


def seal(root, profile, config, adapter=None):
    profile.save(root / "profile.json")
    write(root / "session.json", config)
    names = BASE.copy()
    if adapter:
        dest = root / "adapter"
        if Path(adapter) != dest:
            dest.mkdir()
            for name in EXTRA:
                shutil.copyfile(Path(adapter) / Path(name).name, root / name)
        names |= EXTRA
    write(
        root / "manifest.json",
        dict(schema=SCHEMA, sha256={k: digest(root / k) for k in sorted(names)}),
    )


def verified(path, expected=None):
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected an ORIGAMI bundle directory")
    m = root / "manifest.json"
    if m.is_symlink() or not m.is_file() or m.stat().st_size > 16384:
        raise ValueError("Invalid or incomplete bundle")
    manifest = json.loads(m.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") not in (
        "origami.local/1",
        SCHEMA,
    ):
        raise ValueError("Unknown bundle version")
    if expected and digest(m) != expected:
        raise ValueError("Bundle replaced after loading")
    files = manifest.get("sha256")
    if not isinstance(files, dict) or set(files) not in (BASE, BASE | EXTRA):
        raise ValueError("Unexpected bundle contents")
    if (root / "adapter").is_symlink():
        raise ValueError("Adapter link refused")
    for file, h in files.items():
        src = root / file
        if src.is_symlink() or not src.is_file() or digest(src) != h:
            raise ValueError("Bundle integrity check failed for " + file)
    config = json.loads((root / "session.json").read_text())
    if not isinstance(config, dict) or config.get("has_adapter") != bool(
        EXTRA & set(files)
    ):
        raise ValueError("Adapter manifest mismatch")
    required = {
        "model",
        "k",
        "memory_limit",
        "max_length",
        "history",
        "plan",
        "report",
        "retrieval",
        "base",
        "has_adapter",
    }
    if manifest["schema"] == SCHEMA:
        required.add("product")
    if (
        set(config) != required
        or type(config["has_adapter"]) != bool
        or not isinstance(config["history"], list)
        or not all(isinstance(h, str) and len(h) == 64 for h in config["history"])
    ):
        raise ValueError("Malformed bundle configuration")
    if not isinstance(config["report"], dict) or not isinstance(config["plan"], dict):
        raise ValueError("Invalid bundle report or routing plan")
    if config["has_adapter"] and not (config["model"] and config["base"]):
        raise ValueError("Missing adapter base")
    if config["has_adapter"]:
        metadata = json.loads((root / "adapter/adapter.json").read_text())
        if (
            metadata.get("base") != config.get("base")
            or metadata.get("sha256") != files["adapter/weights.safetensors"]
        ):
            raise ValueError("Adapter identity mismatch")
    return root, config
