"""Independent checks of the scored archive, including label order and adapter hashes."""

import argparse
from pathlib import Path
import math
import numpy as np
from catalog import SEEDS, MODES, digest, panel, read


def verify(root, raw):
    for arch in ("q3", "s3"):
        for task in ("paths", "reviews"):
            if not (root / arch / task / "evaluation" / "eval.json").is_file():
                raise ValueError("Incomplete predictions")
    if raw:
        from origami.benchmark.panel import PINS
        import pyarrow.parquet as pq

        src = raw / "sst2-validation.parquet"
        if digest(src) != PINS["data/" + src.name]:
            raise ValueError("Changed review source")
        records = pq.read_table(src).to_pylist()
        labels = panel(root / "panels/reviews", "answers")
        prompts = panel(root / "panels/reviews", "inputs")
        if len(records) != len(prompts) or len(records) != len(labels):
            raise ValueError("Incomplete SST-2")
        for row, k, q in zip(records, labels, prompts):
            text = " ".join(row["sentence"].split())
            if (
                k != row["label"]
                or "val" + str(row["idx"]) != q["id"]
                or any(v.split("\n")[0] != "Review: " + text for v in q["x"])
            ):
                raise ValueError("Changed SST-2 source or target")

    def readout(z, targets):
        # Independent scalar check. A competitor tie must be wrong.
        return [
            [
                row[j][y] - max(t for c, t in enumerate(row[j]) if c != y)
                for j, y in enumerate(ys)
            ]
            for row, ys in zip(z, targets)
        ]

    def pilot(a, b):
        utilities = []
        for x, y in zip(a, b):
            weak = min(*x, *y)
            utilities.append(
                0.50 * (weak > 0)
                + 0.25 * (min(y) > 0)
                + 0.075 * sum(t > 0 for t in y)
                + 0.10 / (1 + math.exp(max(-50, min(50, -weak))))
            )
        return sum(utilities) / len(utilities)

    if digest(root / "locked.json") != read(root / "lock-hash.json")["sha256"]:
        raise ValueError("Lock mismatch")
    locks = read(root / "locked.json")
    results = read(root / "results.json")
    updates = 0
    trials = 0
    for arch in ("q3", "s3"):
        for task in ("paths", "reviews"):
            folder = root / arch / task
            desc = panel(root / "panels" / task, "run")
            answers = panel(root / "panels" / task, "answers")
            flip = len(desc["vocab"]) - 1
            targets = [[k, flip - k] for k in answers]
            dev = [[r["y"], flip - r["y"]] for r in desc["dev"]]
            table = results[arch + "-" + task]["strategies"]
            evaluation = read(folder / "evaluation" / "eval.json")
            with np.load(folder / "evaluation" / "scores.npz", allow_pickle=False) as f:
                for ix, seed in enumerate(map(str, SEEDS)):
                    job = folder / seed
                    chosen = locks[arch][task][seed]["persistent"]["receipt"]
                    score = {}
                    for mode in MODES:
                        early = []
                        for i in range(1, 13):
                            rec = read(job / mode / f"{i}.json")
                            if digest(job / mode / f"{i}.npz") != rec["sha256"]:
                                raise ValueError("Damaged training archive")
                            if i < 3:
                                early.append(readout(rec["z"], dev))
                            updates += rec["updates"]
                        score[mode] = pilot(*early)
                        trials += 1
                    if chosen["winner"] != max(MODES, key=score.get) or any(
                        abs(score[m] - chosen["pilots"][m]) > 1e-12 for m in MODES
                    ):
                        raise ValueError("Different pilot choice")
                    groups = dict(evaluation["assignments"][seed], base="base")
                    for rule, key in groups.items():
                        rows = f[key].reshape(len(answers), 2, flip + 1).tolist()
                        count = sum(min(v) > 0 for v in readout(rows, targets))
                        if table[rule]["per_seed"][ix] != count:
                            raise ValueError("Wrong paired count")
    if trials != 48 or updates != 11520:
        raise ValueError("Unexpected cost")
    print(
        trials,
        "trajectories,",
        updates,
        "updates. All pilot scores and test counts agree.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--raw", type=Path)
    a = p.parse_args()
    verify(a.root, a.raw)
