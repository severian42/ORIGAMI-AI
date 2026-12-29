"""Check the first unmodified path using the new application panel."""

import json, hashlib, argparse
from pathlib import Path
import numpy as np
from origami.nexus import Nexus
from origami.nexus.model import file_hash
from desk import save


def check(root, name):
    out = root / name
    other = root / "extra" / name
    pins = json.loads((out / "decisions.lock").read_text())
    if file_hash(out / "features.npz") != pins["features.npz"]:
        raise ValueError("Changed features")
    data = {}
    identity = None
    for folder in (out, other):
        with np.load(folder / "features.npz", allow_pickle=False) as h:
            info = json.loads(h["info"].item())
            if identity and identity != info["model"]:
                raise ValueError("Model changed")
            identity = info["model"]
            if info["bank"] != file_hash(folder.parent / "bank.json"):
                raise ValueError("Bank mismatch")
            if data.keys() & set(h["keys"]):
                raise ValueError("Seen inputs")
            data.update(
                zip(
                    h["keys"], zip(h["x"], h["s"], h["other"], strict=True), strict=True
                )
            )
    path = root / "extra" / "challenge.json"
    if (
        file_hash(path)
        != json.loads((path.parent / "inputs.lock").read_text())[path.name]
    ):
        raise ValueError("Changed panel")
    challenge = json.loads(path.read_text())
    train = json.loads((root / "training.json").read_text())
    truth = {c["prompt"]: c["answer"] for g in train + challenge for c in g["cases"]}
    receiver = Nexus(
        lambda p: data[hashlib.sha256(p.encode()).hexdigest()],
        identity=identity,
        verify=lambda p, a: truth[p] == a,
        version="desk.11",
    )
    receiver.restore(out / "fit/private.json", sha256=pins["private.json"])
    if receiver.weights is None:
        raise ValueError("No candidate")
    result = receiver.qualify(challenge)
    save(other / "audit.json", result)
    print(name, result["passed"], result["reasons"])
    print(
        {
            k: sum(r["candidate"][k] for r in result["scores"].values())
            for k in ("losses", "fixes", "correct", "pairs")
        }
    )
    if not result["passed"]:
        try:
            receiver.save(other / "blocked.json", serving=True)
        except ValueError:
            print("Export refused")
        else:
            raise AssertionError("Exported failed receiver")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("name")
    a = p.parse_args()
    check(a.root, a.name)
