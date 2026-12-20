"""Optional local calibration packs from the first release candidate."""

from pathlib import Path
import os, hashlib

DIGESTS = {
    "lfm.npz": "d9fda0542d895b00ccb4d41fd75013fc2286036390d55342cc774a14e440db74",
    "lfm_continuous.npz": "8f2b2f0300e324827885cc6633bf843b1486a5a6792bad3ed6ec4216f0ed8000",
    "smol.npz": "e18a7153e9a8a0d521f769dd5367924b90a9d754a8449aea0ebc88de55250084",
    "smol_continuous.npz": "90eb832913a6a44bef115d716f243b9b31c1ccaddeff0dd6e67ee7f26e98a8c4",
}


def require_pack():
    directory = os.environ.get("ORIGAMI_PROFILE_DIR")
    if not directory:
        raise FileNotFoundError(
            "This legacy operation requires a local RC1 calibration pack. Set ORIGAMI_PROFILE_DIR or use origami.from_pretrained for the portable API."
        )
    return Path(directory).expanduser()


def pack(name):
    path = require_pack() / name
    if (
        name not in DIGESTS
        or not path.is_file()
        or path.stat().st_size > 1048576
        or hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]
    ):
        raise ValueError(f"Missing or incompatible calibration file: {name}")
    return path
