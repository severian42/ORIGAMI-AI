"""Generate three anonymous commands and matched test sequences. No language model required."""

import argparse, hashlib, json, random
from collections import Counter
from itertools import product
from pathlib import Path

SYMBOLS = ("zir", "pel", "vak")
TASKS = ("route", "balance")
SPLITS = {
    "dev": (64, 11),
    "verify": (96, 13),
    "protect": (48, 15),
    "near": (192, 18),
    "far": (192, 36),
    "language": (256, 18),
}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truth(task, w):
    x = y = heading = 0
    for i in w:
        if task == "route":
            if i == 0:
                x += (0, 1, 0, -1)[heading]
            else:
                heading = (heading + (1 if i == 1 else -1)) % 4
        elif task == "balance":
            if i == 0:
                x, y = y, x
            elif i == 1:
                x += 1
            else:
                y -= 1
        elif task == "overwrite":
            if i != 2:
                x = i
        else:
            raise ValueError(task)
    return int(x > 0)


def other(task, seq):
    if task == "route":
        h = 1j
        position = 0j
        for i in seq:
            if i:
                h *= -1j if i == 1 else 1j
            else:
                position += h
        return int(position.real > 0)
    if task == "overwrite":
        return next((i for i in reversed(seq) if i != 2), 0)
    # Which account does each entry reach after all remaining switches?
    net = 0
    for j, i in enumerate(seq):
        if i and seq[j + 1 :].count(0) % 2 == i - 1:
            net += 1 if i == 1 else -1
    return int(net > 0)


def grams(w, n):
    return Counter(zip(*(w[i:] for i in range(n))))


def make(task, n, count, seed, used):
    rng = random.Random(seed)
    rows = []
    for _ in range(500000):
        tag = rng.choices(range(3), k=2)
        k = rng.randint(0, n - 6)
        a = rng.choices(range(3), k=k)
        b = rng.choices(range(3), k=n - 6 - k)
        pair = [tag + a + tag + b + tag, tag + b + tag + a + tag]
        key = tuple(sorted(grams(pair[0], 3).items())), tuple(tag)
        if key in used or truth(task, pair[0]) == truth(task, pair[1]):
            continue
        assert all(grams(pair[0], j) == grams(pair[1], j) for j in (1, 2, 3))
        used.add(key)
        rng.shuffle(pair)
        rows.extend(pair)
        if len(rows) == count * 2:
            return rows
    raise ValueError("Too few disjoint sequences")


def records(rows, y):
    return [
        dict(steps=[SYMBOLS[i] for i in w], y=v) for w, v in zip(rows, y, strict=True)
    ]


def build(root):
    root.mkdir(parents=True, exist_ok=False)
    for j, task in enumerate((*TASKS, "overwrite")):
        path = root / task
        path.mkdir()
        used = set()
        panels = {
            "train": [list(w) for n in range(6) for w in product(range(3), repeat=n)]
        }
        if task != "overwrite":
            for s, (m, n) in SPLITS.items():
                if s == "language" and task != "route":
                    continue
                panels[s] = make(task, n, m, 3900 + 100 * j + len(panels), used)
        else:
            rng = random.Random(42)
            for name in ("verify", "protect"):
                panels[name] = [
                    rng.choices(range(3), k=k)
                    for k in range(
                        10 if name == "verify" else 31, 30 if name == "verify" else 51
                    )
                ]
        seen = set()
        for name, w in panels.items():
            y = [truth(task, x) for x in w]
            assert y == [other(task, x) for x in w]
            assert not seen.intersection(map(tuple, w)) and len(
                set(map(tuple, w))
            ) == len(w)
            seen.update(map(tuple, w))
            write(path / (name + ".json"), w)
            write(path / (name + ".truth"), y)
    write(
        root / "manifest.json",
        {str(f.relative_to(root)): sha(f) for f in root.glob("*/*")},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
