"""Compile a second teacher from verified two-step reviews and isolate decoder-only transfer."""

from pathlib import Path
from itertools import combinations_with_replacement
import argparse, random
from corpus import read, write, digest
from routes import INVERSE, KEYS
from origami.evolve import RelationSpace


def recovered(course):
    model = RelationSpace.compass(INVERSE).session()
    for row in course["trace"]:
        if tuple(row["path"]) != model.ask():
            raise ValueError("Unrecognized decision")
        model.observe(row["path"], row["answer"])
    if list(model.trace)[-1]["after"] != 1 or len(model.trace) > 3:
        raise ValueError("Insufficient or excessive reviews")
    return model.compile()


def build(public, out):
    if read(public / "panels.json")["course"] != digest(public / "course.json"):
        raise ValueError("Incorrect course")
    code = recovered(read(public / "course.json"))
    rng = random.Random(3409)
    rows = []
    train = []
    dev = []
    reserved = []
    for n in range(1, 6):
        groups = [
            p
            for p in combinations_with_replacement([i for i in range(9) if i != 4], n)
            if p <= tuple(8 - i for i in p[::-1])
        ]
        rng.shuffle(groups)
        for j, p in enumerate(groups):
            i = len(rows)
            path = rng.sample(p, n)
            rows.append(path)
            if n > 3:
                reserved.append(i)
                continue
            label = KEYS.index(code.compose([KEYS[k] for k in path]))
            (dev if n == 3 and j >= 40 else train).append([i, label])
    if [len(t) for t in (train, dev, reserved)] != [64, 20, 566]:
        raise ValueError("Incomplete census")
    out.mkdir(exist_ok=False)
    for name, panel in (
        ("text", rows),
        ("train", train),
        ("dev", dev),
        ("reserved", reserved),
    ):
        write(out / (name + ".json"), panel)
    write(
        out / "manifest.json",
        dict(
            course=digest(public / "course.json"),
            files={p.stem: digest(p) for p in sorted(out.glob("*.json"))},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("public", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.public, a.out)
