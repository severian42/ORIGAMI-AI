"""Construct four disjoint panels and a final challenge. The extractor sees no labels."""

import argparse, json, random, hashlib
from itertools import combinations_with_replacement
from pathlib import Path
from origami.benchmark.panel import SOURCE, PINS

TASKS = ("paths", "sst2", "mrpc", "rte")
SPLITS = ("teach", "dev", "verify", "protect", "test")
DIR = "southwest south southeast west center east northwest north northeast".split()


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f, obj):
    with f.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, allow_nan=False)


def read(f):
    return json.loads(f.read_text())


def language(raw, task):
    import pyarrow.parquet as pq

    def data(split):
        f = raw / f"{task}-{split}.parquet"
        if sha(f) != PINS["data/" + f.name]:
            raise ValueError("Wrong source file")
        return pq.read_table(f).to_pylist()

    def units(r):
        return [" ".join(r[k].split()) for k in SOURCE[task]]

    def build(r, split):
        sentences = units(r)
        words = {
            "mrpc": ["different", "equivalent"],
            "rte": ["entailed", "not entailed"],
            "sst2": ["negative", "positive"],
        }[task]
        q = {
            "mrpc": "Do these sentences mean the same thing?",
            "rte": "Does the first statement imply the second?",
            "sst2": "What is the reviewer's sentiment?",
        }[task]
        s = "\n".join(sentences)

        def render(k):
            l, rgt = words[::k]
            return [
                f"{s}\n{q} (A) {l} (B) {rgt}\nChoice:",
                f"Classify the following text.\n{s}\nA: {l} B: {rgt}\nAnswer:",
                f"Use code A for {l} or B for {rgt}.\n{s}\nCode:",
                f"{q}\n---\n{s}\n---\nReply with the letter for {l} [A] or {rgt} [B].\nLetter:",
            ]

        return [
            split + str(r["idx"]),
            list(zip(render(1), render(-1))),
            int(r["label"]),
            [a.casefold() for a in sentences],
        ]

    test = [build(r, "val") for r in data("validation")]
    seen = {s for r in test for s in r[3]}
    pool = data("train")
    random.Random(3701).shuffle(pool)
    fit = []
    for r in pool:
        row = build(r, "train")
        if seen.intersection(row[3]) or not 6 <= sum(
            len(s.split()) for s in row[3]
        ) <= (26 if task == "sst2" else 65):
            continue
        seen.update(row[3])
        fit.append(row)
        if len(fit) == 480:
            break
    if len(fit) != 480:
        raise ValueError("Insufficient disjoint examples")
    return [" A", " B"], [fit[:128], fit[128:224], fit[224:416], fit[416:], test]


def paths():
    rng = random.Random(3701)

    def sample(n, count):
        catalog = [
            s
            for s in combinations_with_replacement((0, 1, 2, 3, 5, 6, 7, 8), n)
            if s < tuple(8 - x for x in s[::-1])
        ]

        def render(seq):
            names = [DIR[i] for i in seq]
            return [
                "Steps: " + ", ".join(names) + "\nNet direction:",
                "Move " + " then ".join(names) + ".\nOverall direction:",
                "Route log\n" + " / ".join(names) + "\nResulting displacement points",
                "Where are we relative to the origin?\n"
                + " -> ".join(names)
                + "\nDirection:",
            ]

        out = []
        for s in rng.sample(catalog, count):
            p = rng.sample(s, n)
            if rng.randrange(2):
                p = [8 - x for x in p]
            x = sum(i % 3 - 1 for i in p)
            y = sum(i // 3 - 1 for i in p)
            target = 4 + (x > 0) - (x < 0) + 3 * ((y > 0) - (y < 0))
            key = "".join(map(str, s))
            out.append(
                (key, list(zip(render(p), render([8 - i for i in p]))), target, [key])
            )
        return out

    return [" " + v for v in DIR], [
        sample(3, 48) + sample(4, 80),
        sample(5, 96),
        sample(7, 192),
        sample(6, 64),
        sample(10, 256),
    ]


def prepare(root, raw):
    for task in TASKS:
        here = root / task
        here.mkdir(parents=True, exist_ok=False)
        labels, panels = paths() if task == "paths" else language(raw, task)
        write(here / "labels.json", labels)
        for split, rows, forms in zip(
            SPLITS, panels, [(0, 1), (0, 1), (2,), (0,), (3,)]
        ):
            prompts = [
                dict(id=i, **{k: p[j] for k, j in zip(("x", "alt"), forms)})
                for i, p, y, g in rows
            ]
            write(here / (split + ".json"), prompts)
            write(here / (split + ".truth"), [[i, y, g] for i, p, y, g in rows])
        print(task, list(map(len, panels)))
    write(
        root / "data.json", {str(f.relative_to(root)): sha(f) for f in root.glob("*/*")}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    prepare(a.root, a.raw)
