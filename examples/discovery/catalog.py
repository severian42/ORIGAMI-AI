"""Rebuild the two comparison panels from local, pinned data. No downloads."""

import argparse, json, random, re, sys
from pathlib import Path
from itertools import combinations_with_replacement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mastery"))
from corpus import VOCAB, prompts, fetch, read, write, digest
from routes import KEYS
from chains import recovered

SEEDS = (3501, 3503, 3509, 3511)
MODES = ("plain", "hard", "active")


def save(root, key, labels, train, dev, test):
    d = root / key
    d.mkdir(parents=True, exist_ok=False)
    rows = train + dev + test
    test_y = [r.pop("y") for r in test]
    if len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Overlapping panels")
    write(d / "run.json", dict(task=key, vocab=labels, train=train, dev=dev))
    write(d / "inputs.json", test)
    write(d / "answers.json", test_y)
    write(
        d / "manifest.json",
        {k: digest(d / (k + ".json")) for k in ("run", "inputs", "answers")},
    )
    print(key, len(train), len(dev), len(test))


def panel(path, key):
    f = path / (key + ".json")
    if read(path / "manifest.json")[key] != digest(f):
        raise ValueError("Changed panel")
    return read(f)


def paths(root, chains, public):
    course = read(public / "course.json")
    if read(chains / "manifest.json")["course"] != digest(public / "course.json"):
        raise ValueError("Wrong teacher")
    teacher = recovered(course)

    def make(p):
        y = KEYS.index(teacher.compose([KEYS[i] for i in p]))
        u = tuple(sorted(p))
        k = min(u, tuple(8 - i for i in u[::-1]))
        return dict(id="".join(map(str, k)), stage=len(p), x=prompts(p), y=y)

    rows = fetch(chains, "text")
    train = [make(rows[i]) for i, _ in fetch(chains, "train")]
    dev = [make(rows[i]) for i, _ in fetch(chains, "dev")[:16]]
    dev.extend(make(p) for p in [q for q in rows if len(q) == 4][:16])
    test = []
    rng = random.Random(3500)
    for length in (6, 7):
        groups = [
            p
            for p in combinations_with_replacement(
                [i for i in range(9) if i != 4], length
            )
            if p <= tuple(8 - i for i in p[::-1])
        ]
        for g in rng.sample(groups, 512):
            row = make(rng.sample(g, length))
            x = sum(i % 3 - 1 for i in g)
            y = sum(i // 3 - 1 for i in g)
            if row["y"] != 4 + (x > 0) - (x < 0) + 3 * ((y > 0) - (y < 0)):
                raise ValueError("Code mismatch")
            test.append(row)
    save(root, "paths", [" " + k for k in VOCAB], train, dev, test)


def reviews(root, raw):
    import pyarrow.parquet as pq
    from origami.benchmark.panel import PINS

    def load(split):
        f = raw / ("sst2-" + split + ".parquet")
        if digest(f) != PINS["data/" + f.name]:
            raise ValueError("Wrong SST-2 snapshot")
        return pq.read_table(f).to_pylist()

    def text(r):
        return " ".join(r["sentence"].split())

    def keys(r):
        w = re.findall(r"\w+", text(r).casefold())
        return {tuple(w)} | {tuple(w[i : i + 5]) for i in range(len(w) - 4)}

    def make(r, shift, split):
        def render(a, b):
            if shift:
                return f"Review: {text(r)}\nSentiment? (A) {a} (B) {b}\nChoice:"
            return f"{text(r)}\nA: {a} B: {b}\nAnswer:"

        return dict(
            id=split + str(r["idx"]),
            stage=1,
            x=[render("negative", "positive"), render("positive", "negative")],
            y=int(r["label"]),
        )

    valid = load("validation")
    seen = set().union(*(keys(r) for r in valid))
    train = load("train")
    rng = random.Random(3502)
    rng.shuffle(train)
    slots = [[], []]
    for r in train:
        pool = slots[r["label"]]
        k = keys(r)
        if (
            len(pool) < 64
            and 5 <= len(text(r).split()) <= 14
            and not seen.intersection(k)
        ):
            pool.append(make(r, len(pool) >= 32, "train"))
            seen.update(k)
        if all(len(p) == 64 for p in slots):
            break
    first = slots[0][:32] + slots[1][:32]
    dev = slots[0][32:] + slots[1][32:]
    rng.shuffle(first)
    rng.shuffle(dev)
    if (len(first), len(dev), len(valid)) != (64, 64, 872):
        raise ValueError("Incomplete benchmark")
    save(
        root, "reviews", [" A", " B"], first, dev, [make(r, True, "val") for r in valid]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chains", "public", "raw", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths(a.out, a.chains, a.public)
    reviews(a.out, a.raw)
