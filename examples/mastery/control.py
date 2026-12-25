"""Post-hoc SmolLM3 attribution. Keep the original decoder-only audit untouched."""

import random
import numpy as np
from corpus import fetch, read, write
from native_fit import learn
from readout import measure
from extract import args


def run(a):
    a.pilot = False
    a.controls = True
    a.branch = a.out / "controls"
    a.branch.mkdir(exist_ok=True)
    text = fetch(a.data, "text")
    length = np.array([len(text[i]) for i, _ in fetch(a.data, "train")])
    for seed in (3407, 3413):
        key = f"adaptive-{seed}"
        r = a.branch / key
        prior = read(a.out / key / "trial.json")
        if not (r / "trial.json").exists():
            orders = []
            learn(a, seed, 0.00065, 4, "adaptive", 64, r, record=orders)
            write(r / "batches.json", orders)
        result = read(r / "trial.json")
        if any(
            result[k] != prior[k]
            for k in ("trace", "best", "identifier", "inputs", "profile")
        ):
            raise ValueError("Adaptive schedule replay failed")
        orders = read(r / "batches.json")
        permutation = np.arange(len(length))
        rng = random.Random(7000 + seed)
        for n in sorted(set(length)):
            group = np.flatnonzero(length == n).tolist()
            rng.shuffle(group)
            permutation[group] = group[1:] + group[:1]
        if np.any(permutation == np.arange(len(length))):
            raise ValueError("Not a derangement")
        shuffled = []
        for order, row in zip(orders, prior["trace"], strict=True):
            shuffled.append(
                permutation[order].tolist() if row["review"]["reviews"] else order
            )
            if not np.array_equal(length[order], length[shuffled[-1]]) or sorted(
                np.bincount(order, minlength=64)
            ) != sorted(np.bincount(shuffled[-1], minlength=64)):
                raise ValueError("Mismatched exposure")
        for mode in ("shuffled", "active_ce"):
            folder = a.branch / f"{mode}-{seed}"
            if (folder / "trial.json").exists():
                continue
            used = []
            learn(
                a,
                seed,
                0.00065,
                4,
                mode,
                64,
                folder,
                record=used,
                replay=shuffled if mode == "shuffled" else None,
            )
            write(folder / "batches.json", used)
    if not (a.branch / "read.json").exists():
        measure(a)


if __name__ == "__main__":
    run(args().parse_args())
