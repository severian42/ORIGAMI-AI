"""Freeze selective corrections on the second panel before opening its targets."""

from dataclasses import replace
from pathlib import Path
import argparse
import numpy as np
from lock37 import run, check
from origami.evolve.selective_receiver import _fit_one, _selective
from origami.evolve.synthesis import _rank


def compile_selective(t, d):
    base, new, report = _selective(
        t, d, list(range(t.z.shape[-1] - 1, -1, -1)), controls=True
    )
    pool = report["searches"]
    ordinary = pool["probe"]["trials"] + pool["extra"]["trials"]
    main = pool["probe"]["trials"] + pool["aligned"]["trials"]

    def best(rows):
        item = max(rows, key=_rank)
        return _fit_one(t, base, item["recipe"], item["threshold"])

    static = best([r for r in main if r["recipe"][0] == "embedding"])
    h = t.h.copy()
    h[:, :, 1] = np.roll(h[:, :, 1], 1, axis=0)
    y = np.random.default_rng(3702).permutation(t.y)
    readers = dict(
        existing=base,
        probe=best(pool["probe"]["trials"]),
        ordinary36=best(ordinary),
        aligned=best(pool["aligned"]["trials"]),
        embedding=static,
        proposal=new,
        always=replace(new, threshold=0.0),
        wrong_reverse=_fit_one(replace(t, h=h), base, new.recipe, new.threshold),
        permuted=_fit_one(replace(t, y=y), base, new.recipe, new.threshold),
        static_always=replace(static, threshold=0.0),
    )
    report["fingerprints"] = {k: v.fingerprint() for k, v in readers.items()}
    return readers, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out, compile_selective)
    print(check(args.root, args.out))
