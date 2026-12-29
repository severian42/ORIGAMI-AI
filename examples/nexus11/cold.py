"""Cold replay of the first chronological path against the original local checkpoint."""

from pathlib import Path
import argparse, hashlib, json
import numpy as np
from origami.nexus import Nexus, observe, Limits
from origami.nexus.model import identify, file_hash


def cold(model, root, out):
    pins = json.loads((out / "decisions.lock").read_text())
    if file_hash(out / "features.npz") != pins["features.npz"]:
        raise ValueError("Feature digest")
    with np.load(out / "features.npz", allow_pickle=False) as data:
        info = json.loads(data["info"].item())
        sample = dict(
            zip(data["keys"], zip(data["x"], data["s"], data["other"]), strict=True)
        )
    if identify(model) != info["model"]:
        raise ValueError("Base changed")
    test = json.loads((root / "test.json").read_text())
    prompts = [c["prompt"] for g in test[::16] for c in g["cases"]]
    with observe(
        model,
        backend=info["backend"],
        limits=Limits(memory_gib=22, reserve_gib=8, swap_growth_gib=0.75),
        folder=out,
    ) as source:

        def check(p):
            x, s, o = source(p)
            expected = sample[hashlib.sha256(p.encode()).hexdigest()]
            for got, ref in zip((x, s, o), expected, strict=True):
                np.testing.assert_array_equal(got, ref)
            return x, s, o

        train = json.loads((root / "training.json").read_text())
        truth = {c["prompt"]: c["answer"] for g in train for c in g["cases"]}

        def route(p):
            if p in truth:
                return sample[hashlib.sha256(p.encode()).hexdigest()]
            return check(p)

        receiver = Nexus(
            route,
            identity=info["model"],
            verify=lambda p, a: truth[p] == a,
            version="desk.11",
        )
        receiver.restore(out / "fit/private.json", sha256=pins["private.json"])
        weights = np.load(out / "fit/states.npy", allow_pickle=False)[0, -1, 0]
        count = 0
        for p in prompts:
            answer = receiver.decide(p)
            x, s, o = sample[hashlib.sha256(p.encode()).hexdigest()]
            x = x.astype(float)
            delta = (x / np.linalg.norm(x)) @ weights
            np.testing.assert_allclose(
                answer.margin, float(s[1]) - float(s[0]) + delta, atol=1e-11
            )
            count += int(answer.changed)
        print("Exact replays", len(prompts), "flips", count, source.stats())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("model", "root", "out"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    cold(a.model, a.root, a.out)
