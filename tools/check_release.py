"""Verify source and wheel against the Git index. Does not publish anything."""

from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import json, re, subprocess, sys, tarfile, hashlib


def check(ok, name):
    if not ok:
        raise ValueError("Release check failed for " + str(name))


def one(out, pattern):
    files = list(out.glob(pattern))
    check(len(files) == 1, pattern)
    return files[0]


def scan(name, blob):
    path = PurePosixPath(name)
    check(not path.is_absolute() and ".." not in path.parts and "\\" not in name, name)
    check(
        path.suffix.lower()
        not in {
            ".npz",
            ".npy",
            ".log",
            ".pem",
            ".key",
            ".gguf",
            ".pt",
            ".bin",
            ".origami",
            ".sqlite",
            ".safetensors",
            ".pkl",
            ".zip",
            ".pyc",
        },
        name,
    )
    check(len(blob) < 2**21 and b"\x00" not in blob, name)
    check(
        not re.search(
            rb"/(?:Users|home)/|[a-z]:\\users\\|BEGIN [A-Z ]*PRIVATE KEY|(?:ghp_|sk-proj-|hf_)[a-zA-Z0-9_]{24,}",
            blob,
            re.I,
        ),
        name,
    )


def main(out):
    listed = (
        subprocess.check_output(["git", "ls-files", "-z"])
        .decode()
        .strip("\0")
        .split("\0")
    )
    check("README.md" in listed, "run from the repository root")
    src = {}
    for name in listed:
        path = Path(name)
        check(path.is_file() and not path.is_symlink(), name)
        data = path.read_bytes()
        check(data == subprocess.check_output(["git", "show", ":" + name]), name)
        scan(name, data)
        src[name] = data
    profile = "src/origami/compiler/default.json"
    check(json.loads(src[profile])["meta"]["profile"] == "synthetic-v1", profile)
    with ZipFile(one(out, "*.whl")) as z:
        check(
            z.testzip() is None and len(z.namelist()) == len(set(z.namelist())),
            "wheel CRC",
        )
        for n in z.namelist():
            data = z.read(n)
            scan(n, data)
            if n.startswith("origami/"):
                check(data == src["src/" + n], n)
            else:
                check(".dist-info/" in n, n)
        for n in src:
            if n.startswith("src/origami/"):
                check(z.read(n[4:]) == src[n], n)
        for item in ["LICENSE", "NOTICE.md"]:
            check(
                any(
                    n.endswith("/" + item) and z.read(n) == src[item]
                    for n in z.namelist()
                ),
                item,
            )
    with tarfile.open(one(out, "*.tar.gz")) as t:
        members = set()
        for item in t:
            check(item.isfile() or item.isdir(), item.name)
            check(
                not (
                    item.uname or item.gname or item.uid or item.gid or item.pax_headers
                ),
                "run tools/normalize_sdist.py on the source archive",
            )
            if item.isdir():
                continue
            data = t.extractfile(item).read()
            scan(item.name, data)
            name = item.name.split("/", 1)[1]
            check(name not in members, name)
            members.add(name)
            if name in src:
                check(src[name] == data, name)
            else:
                check(
                    name in ("PKG-INFO", "setup.cfg")
                    or name.startswith("src/origami_local.egg-info/"),
                    name,
                )
        check(
            all(n.startswith(".") or n in members for n in src),
            "incomplete source archive",
        )
    if list(out.glob("*.zip")):
        with ZipFile(one(out, "*.zip")) as z:
            check(z.testzip() is None, "repository zip")
            files = {
                n.removeprefix("ORIGAMI/"): z.read(n)
                for n in z.namelist()
                if not n.endswith("/")
            }
            check(files == src, "repository archive")
    print("Validated", len(src), "tracked files, packaged contents and notices")
    print("Synthetic profile SHA256", hashlib.sha256(src[profile]).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
