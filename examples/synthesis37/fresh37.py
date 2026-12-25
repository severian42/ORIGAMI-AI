"""Follow-up on new confirmation, protection and challenge units. Reuse only the fitting panels."""

import argparse, random, shutil
from itertools import combinations_with_replacement
from pathlib import Path
from data37 import read, sha, write, SOURCE, TASKS, PINS, DIR


def natural(raw, t, seen):
    import pyarrow.parquet as pq

    path = raw / f"{t}-train.parquet"
    if sha(path) != PINS["data/" + path.name]:
        raise ValueError("Wrong revision")
    pool = pq.read_table(path).to_pylist()
    random.Random(3702).shuffle(pool)
    for row in pool:
        s = [" ".join(row[k].split()) for k in SOURCE[t]]
        g = [x.casefold() for x in s]
        if seen.intersection(g) or not 6 <= sum(len(x.split()) for x in g) <= (
            26 if t == "sst2" else 65
        ):
            continue
        seen.update(g)
        words = {
            "sst2": ["negative", "positive"],
            "mrpc": ["different", "equivalent"],
            "rte": ["entailed", "not entailed"],
        }[t]
        q = {
            "mrpc": "Do these sentences mean the same thing?",
            "rte": "Does the first statement imply the second?",
            "sst2": "What is the reviewer's sentiment?",
        }[t]
        text = "\n".join(s)

        def ask(a, b):
            return [
                f"{q}\n{text}\nA stands for {a}. B stands for {b}.\nMy selection is",
                f"{text}\n{q} (A) {a} (B) {b}\nChoice:",
                f"Options | A = {a} | B = {b}\n{text}\n{q}\nPick one:",
            ]

        yield (
            "train" + str(row["idx"]),
            list(zip(ask(*words), ask(*words[::-1]))),
            int(row["label"]),
            g,
        )


def paths(seen):
    rng = random.Random(3702)
    for n, num in [(11, 192), (6, 96), (12, 160), (13, 160)]:
        catalog = [
            p
            for p in combinations_with_replacement((0, 1, 2, 3, 5, 6, 7, 8), n)
            if p < tuple(8 - i for i in p[::-1]) and "".join(map(str, p)) not in seen
        ]
        for p in rng.sample(catalog, num):
            key = "".join(map(str, p))
            seq = rng.sample(p, n)
            if rng.randrange(2):
                seq = [8 - i for i in seq]

            def ask(seq):
                labels = [DIR[i] for i in seq]
                return [
                    "Starting from home, walk "
                    + " and ".join(labels)
                    + ".\nNet direction:",
                    "Steps: " + ", ".join(labels) + "\nNet direction:",
                    "Travel log: " + " | ".join(labels) + ".\nBearing from start:",
                ]

            x = sum(i % 3 - 1 for i in seq)
            y = sum(i // 3 - 1 for i in seq)
            yield key, list(zip(ask(seq), ask([8 - i for i in seq]))), 4 + (x > 0) - (
                x < 0
            ) + 3 * ((y > 0) - (y < 0)), [key]


def prepare(old, raw, new):
    info = read(old / "data.json")
    for t in TASKS:
        source = old / t
        folder = new / t
        folder.mkdir(parents=True, exist_ok=False)
        seen = set()
        for f in source.iterdir():
            if sha(f) != info[t + "/" + f.name]:
                raise ValueError("Changed source")
            if f.suffix == ".truth":
                seen.update(s for _, _, g in read(f) for s in g)
            if f.stem in ("teach", "dev", "labels"):
                shutil.copyfile(f, folder / f.name)
        stream = paths(seen) if t == "paths" else natural(raw, t, seen)
        for j, (split, n) in enumerate(
            [("verify", 192), ("protect", 96), ("test", 320)]
        ):
            data = [next(stream) for _ in range(n)]
            write(
                folder / (split + ".json"), [dict(id=i, x=q[j]) for i, q, _, _ in data]
            )
            write(folder / (split + ".truth"), [(i, y, g) for i, _, y, g in data])
    write(new / "data.json", {str(f.relative_to(new)): sha(f) for f in new.glob("*/*")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "raw", "new"):
        p.add_argument(k, type=Path)
    prepare(**vars(p.parse_args()))
