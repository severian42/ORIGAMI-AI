"""Post-hoc measurement only. Never promote a rerun on expanded versions of opened tests."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import argparse

from origami import RSI, RecursiveLearner
from skills import TRANSFER, make


def expanded(task):
    d = task.lesson()
    base = d["test"]["target"]
    rows = []
    # Order 111 first. Same examples, IDs, facts and labels under all 8 layouts.
    for record, colon, period in product((1, 0), repeat=3):
        for example in base:
            q = example["prompt"]
            if not record:
                q = q.replace(" record ", " ", 1)
            if not colon:
                q = q.replace(": ", " | ", 1)
            if not period:
                q = q.replace(".\n", "\n", 1)
            code = f"{record}{colon}{period}"
            rows.append(dict(example, prompt=q, pair=f"{code}-{example['pair']}"))
    d["test"]["target"] = rows
    return RSI(d)


def measure(model, backend, study, out):
    source = study / "sources"
    learner = RecursiveLearner.load(source / "recipe.json")
    learner.verify_sources(source)
    out.mkdir(parents=True, exist_ok=False)
    total = Counter()
    for i, spec in enumerate(TRANSFER):
        task, space = make(spec)
        panel = expanded(task)
        for seed in (42, 73):
            before = study / f"{i}-{seed}-learned"
            dest = out / before.name
            result = learner.run(
                model, panel, space, out=dest, backend=backend, seed=seed
            )
            panel.verify_run(dest)
            old = json.loads((before / "report.json").read_text())
            if result["report"]["identifier"] != old["identifier"]:
                raise ValueError("Adapter differs")

            def target(folder):
                return [
                    x
                    for x in map(
                        json.loads,
                        (folder / "predictions.jsonl").read_text().splitlines(),
                    )
                    if x["panel"] == "target"
                ]

            rows = target(dest)
            if [r["deployed"] for r in rows[:24]] != [
                r["deployed"] for r in target(before)
            ]:
                raise ValueError("Original predictions differ")
            pairs = {}
            for r in rows:
                k = r["pair"]
                pairs[k] = pairs.get(k, True) and r["expected"] == r["deployed"]
            scores = Counter()
            for k, ok in pairs.items():
                scores[k[:3]] += int(ok)
            total.update(scores)
            print(dest.name, dict(scores), flush=True)
    print("all", dict(total))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", default="auto")
    args = p.parse_args()
    measure(args.model, args.backend, args.study, args.out)
