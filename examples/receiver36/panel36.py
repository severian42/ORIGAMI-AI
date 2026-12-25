"""Prepare public paired tasks offline. Only this step and the final scorer handle labels from validation."""

from pathlib import Path
import argparse, sys, random, re
from itertools import combinations_with_replacement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "discovery"))
from catalog import panel, read, write, digest, VOCAB, save
from origami.benchmark.panel import PINS, SOURCE

TASKS = ("paths", "sst2", "mrpc", "rte")
SEEDS = (3601, 3607, 3613)
ARCH = ("q3", "s3")


def render(task, r):
    text = [" ".join(r[k].split()) for k in SOURCE[task]]
    if task == "sst2":
        a = f"Review: {text[0]}\nSentiment?"
        b = text[0]
        labels = ["negative", "positive"]
    elif task == "mrpc":
        a = f"Sentence 1: {text[0]}\nSentence 2: {text[1]}\nSame meaning?"
        b = f"{text[0]}\n{text[1]}\nAre these paraphrases?"
        labels = ["no", "yes"]
    elif task == "rte":
        a = f"Premise: {text[0]}\nHypothesis: {text[1]}\nDoes the premise imply the hypothesis?"
        b = f"{text[0]}\nDoes this imply that {text[1]}?"
        labels = ["yes", "no"]
    else:
        raise ValueError("Unknown source")
    return [
        query
        for left, right in (labels, labels[::-1])
        for query in (
            f"{a} (A) {left} (B) {right}\nChoice:",
            f"{b}\nA: {left} B: {right}\nAnswer:",
        )
    ]


def build_text(root, raw, task):
    import pyarrow.parquet as pq

    def load(split):
        f = raw / f"{task}-{split}.parquet"
        if digest(f) != PINS["data/" + f.name]:
            raise ValueError("Wrong input")
        return pq.read_table(f).to_pylist()

    def units(r):
        return [" ".join(r[k].casefold().split()) for k in SOURCE[task]]

    def make(r, split):
        u = render(task, r)
        return dict(id=split + str(r["idx"]), x=u[::2], alt=u[1::2], y=int(r["label"]))

    valid = load("validation")
    seen = {s for r in valid for s in units(r)}
    train = load("train")
    rng = random.Random(3610)
    rng.shuffle(train)
    approved = []
    for r in train:
        u = units(r)
        if any(s in seen for s in u) or not 6 <= sum(len(s.split()) for s in u) <= (
            20 if task == "sst2" else 52
        ):
            continue
        seen.update(u)
        approved.append(make(r, "train"))
        if len(approved) == 128:
            break
    if len(approved) != 128:
        raise ValueError("Small pool")
    save(
        root,
        task,
        [" A", " B"],
        approved[:64],
        approved[64:],
        [make(r, "val") for r in valid],
    )


def paths(root, chains):
    from corpus import prompts
    from chains import recovered
    from routes import KEYS

    teacher = recovered(read(chains / "course.json"))

    def make(p):
        u = tuple(sorted(p))
        k = min(u, tuple(8 - i for i in u[::-1]))
        x = sum(i % 3 - 1 for i in p)
        y = sum(i // 3 - 1 for i in p)
        t = 4 + (x > 0) - (x < 0) + 3 * ((y > 0) - (y < 0))
        if KEYS.index(teacher.compose([KEYS[i] for i in p])) != t:
            raise ValueError("Incorrect target")
        return dict(
            id="".join(map(str, k)),
            x=prompts(p),
            alt=[
                "Move " + " then ".join(VOCAB[i] for i in q) + ".\nOverall direction:"
                for q in [p, [8 - i for i in p]]
            ],
            y=t,
        )

    rng = random.Random(3600)

    def sample(length, n):
        options = [
            g
            for g in combinations_with_replacement((0, 1, 2, 3, 5, 6, 7, 8), length)
            if g < tuple(8 - i for i in g[::-1])
        ]
        return [make(rng.sample(g, length)) for g in rng.sample(options, n)]

    save(
        root,
        "paths",
        [" " + k for k in VOCAB],
        sample(1, 4) + sample(2, 12) + sample(3, 48),
        sample(4, 32) + sample(5, 32),
        sample(8, 256) + sample(9, 256),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["course", "raw", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    paths(a.out, a.course)
    for t in TASKS[1:]:
        build_text(a.out, a.raw, t)
