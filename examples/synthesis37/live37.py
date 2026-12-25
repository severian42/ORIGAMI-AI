"""Replay an accepted route experiment with just the installed public inference API."""

from pathlib import Path
import argparse
import numpy as np
from origami.evolve import Evolve, EvolveConfig
from data37 import read, sha


def replay(root, model, arch):
    import mlx.core as mx

    mx.set_cache_limit(1024**3)
    task = "paths"
    folder = root / "cases" / task

    def rows(name):
        x = read(folder / (name + ".json"))
        y = read(folder / (name + ".truth"))
        if [v["id"] for v in x] != [i for i, _, _ in y]:
            raise ValueError("Misaligned rows")
        return [dict(r, y=t[1]) for r, t in zip(x, y)]

    cfg = EvolveConfig(tokens=6, batch=24, depth=2, candidates=0)
    with Evolve(model, backend="mlx", config=cfg, max_weight_gb=8) as e:
        stamp = e.fold.identifier()
        if e.profile != read(root / arch / "capture.json")["model"]:
            raise ValueError("Wrong checkpoint")
        receiver = e.synthesize_receiver(
            train=rows("teach"),
            development=rows("dev"),
            verification=rows("verify"),
            protected=rows("protect"),
            labels=read(folder / "labels.json"),
            inverse=list(range(8, -1, -1)),
            selective=True,
        )
        receiver.verify()
        if not receiver.accepted:
            raise ValueError(receiver.explain())
        out = receiver.predict(read(folder / "test.json"))
        if e.fold.identifier() != stamp:
            raise ValueError("Fold changed")
        pred = [x["indices"] for x in out["rows"]]
        lock = root / "locked"
        name = arch + "-paths/test.npz"
        if sha(lock / name) != read(lock / "seal.json")["outputs"][name]:
            raise ValueError("Changed predictions")
        with np.load(lock / name, allow_pickle=False) as saved:
            if saved["keys"].tolist() != [
                x["id"] for x in out["rows"]
            ] or not np.array_equal(saved["proposal"], pred):
                raise ValueError("Different replay")
        print(
            arch,
            receiver.explain(),
            "Matched",
            len(pred),
            "pairs.",
            receiver.report["retained_bytes"],
            "bytes.",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("arch", choices=("q3", "s3"))
    replay(**vars(p.parse_args()))
