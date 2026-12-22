"""Evaluate one previously exported sentiment adapter. Never refit on validation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

from origami.evolve import load_verified, validate


def score(model, lesson, rows):
    validate(lesson)
    labels = ["negative", "positive"]
    prompts = ["Review: " + r["sentence"] + "\nSentiment:" for r in rows]
    answers = [labels[r["label"]] for r in rows]
    if len(rows) != 872 or set(r["label"] for r in rows) != {0, 1}:
        raise ValueError("Use the complete labeled SST-2 validation split")
    private = [
        r for k in ("lessons", "calibration", "discover", "anchors") for r in lesson[k]
    ]
    private.extend(
        r for k in ("validation", "test") for group in lesson[k].values() for r in group
    )
    from origami.learning.trainer import normalize

    def keys(q):
        return normalize(q), tuple(model.tok.encode(q, add_special_tokens=False))

    seen = {k for r in private for k in keys(r["prompt"])}
    for q in prompts:
        if seen.intersection(keys(q)):
            raise ValueError("Overlap with practice, audit or another validation row")
        seen.update(keys(q))
    prefix = "".join(
        r["prompt"] + " " + r["answer"].strip() + "\n" for r in lesson["lessons"]
    )
    if len(lesson["lessons"]) != 8:
        raise ValueError("Use the eight-example sentiment lesson")
    result = dict(
        n=len(rows), classes=dict(Counter(answers)), routed=sum(model.route(prompts))
    )
    hits = {}
    for arm, context in [("original", ""), ("eight_shot", prefix), ("evolve", "")]:
        start = perf_counter()
        positions = model.work["decode_positions"]
        pred = model.generate([context + q for q in prompts], original=arm != "evolve")
        b = [x == y for x, y in zip(pred, answers, strict=True)]
        hits[arm] = b
        result[arm] = dict(
            seconds=perf_counter() - start,
            positions=model.work["decode_positions"] - positions,
            correct=sum(b),
            valid=sum(x in labels for x in pred),
            predictions_sha256=hashlib.sha256(json.dumps(pred).encode()).hexdigest(),
        )
        print(arm, result[arm], flush=True)
    result["gained"] = sum(
        b and not a for a, b in zip(hits["eight_shot"], hits["evolve"])
    )
    result["lost"] = sum(
        a and not b for a, b in zip(hits["eight_shot"], hits["evolve"])
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--lesson", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", type=Path)
    source.add_argument("--download-validation", action="store_true")
    args = p.parse_args()
    if args.parquet:
        import pyarrow.parquet as pq

        rows = pq.read_table(args.parquet).to_pylist()
    else:
        from datasets import load_dataset

        rows = list(
            load_dataset("stanfordnlp/sst2", split="validation", streaming=True).take(
                873
            )
        )
    lesson = json.loads(args.lesson.read_text(encoding="utf8"))
    with load_verified(
        args.model, args.run / "skill.safetensors", args.run / "report.json"
    ) as model:
        result = score(model, lesson, rows)
    with (args.run / "sst2-validation.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(result)


if __name__ == "__main__":
    main()
