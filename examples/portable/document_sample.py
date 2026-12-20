"""Stable article-balanced sample. Separate public inputs from evaluator keys."""

import json, random, sys, re
from pathlib import Path


def sample(source, split, out):
    data = json.loads(Path(source).read_text())["data"]
    rng = random.Random(7467 if split == "fit" else 5982)
    rng.shuffle(data)
    records = []
    key = []
    for article in data:
        if split == "fit" and len(records) >= 64:
            break
        options = [[], [], []]
        for p in article["paragraphs"]:
            c = p["context"]
            if not 200 <= len(c) <= 880:
                continue
            for qa in p["qas"]:
                answers = qa["answers"]
                if len(qa["question"]) > 160:
                    continue
                if qa["is_impossible"]:
                    k = 2
                elif all(len(a["text"].split()) >= 2 for a in answers):
                    k = 0
                elif all(len(a["text"].split()) == 1 for a in answers):
                    k = 1
                else:
                    continue
                options[k].append((p, qa))
        used = set()
        for k in [0, 0, 1, 2]:
            if split == "fit" and len(records) >= 64:
                break
            pool = [(p, qa) for p, qa in options[k] if p["context"] not in used]
            if not pool:
                continue
            p, qa = rng.choice(pool)
            used.add(p["context"])
            records.append(
                dict(id=qa["id"], passage=p["context"], question=qa["question"])
            )
            key.append(
                dict(
                    id=qa["id"],
                    article=article["title"],
                    group=["multi", "single", "null"][k],
                    answers=qa["answers"],
                )
            )
    for name, rows in [("input", records), ("key", key)]:
        dst = Path(out) / (split + "." + name + ".jsonl")
        with dst.open("x") as f:
            for row in rows:
                print(json.dumps(row), file=f)
    print(split, len(set(r["article"] for r in key)), len(records))


if __name__ == "__main__":
    sample(*sys.argv[1:])
