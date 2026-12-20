"""Normalize generated sdist metadata in place before distribution."""

import copy
import gzip
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile


def normalize(path):
    if (
        path.is_symlink()
        or not path.name.startswith("origami_local-")
        or not path.name.endswith(".tar.gz")
    ):
        raise ValueError("Expected an ORIGAMI source archive")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / "dist"
        with (
            tarfile.open(path, "r:gz") as src,
            dest.open("wb") as out,
            gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w") as t,
        ):
            for m in src:
                if (
                    not (m.isfile() or m.isdir())
                    or ".." in PurePosixPath(m.name).parts
                    or not m.name.startswith(path.name[:-7])
                ):
                    raise ValueError("Unexpected archive entry")
                c = copy.copy(m)
                c.pax_headers = {}
                c.uid = c.gid = c.mtime = 0
                c.uname = c.gname = ""
                c.mode = 0o755 if m.isdir() else 0o644
                t.addfile(c, src.extractfile(m) if m.isfile() else None)
        os.replace(dest, path)


if __name__ == "__main__":
    normalize(Path(sys.argv[1]))
