"""Offline evidence readers. Fitting imports only old, explicitly reassigned development data."""

from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from origami.nexus.experience import prepare, compile_experience
from origami.nexus.model import file_hash

MODELS = ("inkling", "qwen")


def load(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    with p.open("x") as f:
        json.dump(data, f, indent=1, sort_keys=True, allow_nan=False)


def verify_file(p, stamp):
    if file_hash(p) != stamp[p.name]:
        raise ValueError("Digest mismatch " + p.name)


def read_bank(path):
    with np.load(path, allow_pickle=False) as a:
        data = dict(
            zip(a["keys"], zip(a["x"], a["s"], a["other"], strict=True), strict=True)
        )
        meta = load_info(a)

    def reader(p):
        return data[sha256(p.encode()).hexdigest()]

    return reader, meta


def load_info(a):
    return dict(**json.loads(a["info"].item()), runs=json.loads(a["runs"].item()))


def paired(rows, read):
    truth = {c["prompt"]: c["answer"] for g in rows for c in g["cases"]}
    return prepare(
        compile_experience([dict(g, role="dev") for g in rows]),
        read,
        lambda p, a: truth[p] == a,
    )


def old(source, name):
    r = source / name
    pins = load(r / "decisions.lock")
    for n in ("states.npy", "private.json"):
        verify_file(r / "fit" / n, pins)
    verify_file(r / "features.npz", pins)
    with np.load(r / "features.npz", allow_pickle=False) as a:
        identity = load_info(a)["model"]
    h = source / "extra"
    for n in ("challenge.json", "bank.json"):
        verify_file(h / n, load(h / "inputs.lock"))
    read, meta = read_bank(h / name / "features.npz")
    if meta["model"] != identity or meta["bank"] != file_hash(h / "bank.json"):
        raise ValueError("Old model or panel mismatch")
    return (
        paired(load(h / "challenge.json"), read),
        np.load(r / "fit/states.npy", mmap_mode="r", allow_pickle=False)[
            0, -1, 0
        ].copy(),
        identity,
    )
