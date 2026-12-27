"""Check reported counts without importing the learner, MLX, NumPy or any model."""

import argparse
from collections import Counter, defaultdict
import json

from pathlib import Path


def read(file):
    return json.loads(file.read_bytes())


def correct(scores):
    if len(scores) != 40:
        raise ValueError("Unexpected panel length")
    return [(s >= 0) == (i % 2 == 0) for i, s in enumerate(scores)]


def pairs(flags):
    return sum(x and y for x, y in zip(flags[::2], flags[1::2]))


def recount(runs, summary):
    result = read(summary)
    totals = defaultdict(Counter)
    failure = Counter()
    routes = Counter()
    per = defaultdict(Counter)
    files = list(runs.glob("*/audit.json"))
    if len(files) != 4:
        raise ValueError("Require exactly four audits")
    for f in files:
        for b, stages in enumerate(read(f)["stages"]):
            order = read(f.parent / "done.json")["order"][b]
            for j, task in enumerate(order):
                routes.update(stages[-1][task]["branch"])
                base = correct(stages[j][task]["margins"]["base"])
                for mode in result["table"]["all"]:
                    z = [s[task]["margins"][mode] for s in stages[j:]]
                    rows = [correct(x) for x in z]
                    c = totals[mode]
                    c["immediate"] += pairs(rows[0])
                    c["final"] += pairs(rows[-1])
                    c["correct"] += sum(rows[-1])
                    c["base_damage"] += sum(x and not y for x, y in zip(base, rows[-1]))
                    c["acquired"] += sum(y and not x for x, y in zip(base, rows[0]))
                    if mode == "adaptive":
                        outcomes = per[task]
                        outcomes["pairs"] += pairs(rows[-1])
                        outcomes["same"] += sum(
                            (a >= 0) == (b >= 0)
                            for a, b in zip(z[-1][::2], z[-1][1::2])
                        )
                        outcomes["ranked"] += sum(
                            a > b for a, b in zip(z[-1][::2], z[-1][1::2])
                        )
                    if j == 3:
                        continue
                    for x, v in zip(base, zip(*rows)):
                        loss = v[0] and not all(v)
                        c["eligible"] += v[0]
                        c["lost"] += loss
                        c["end"] += v[0] and not v[-1]
                        c["learned"] += v[0] and not x
                        c["forgotten_fixes"] += loss and not x
                        if loss and mode == "adaptive":
                            next_index = j + v.index(False)
                            rec = read(f.parent / f"{b}-{next_index}.json")["arc"]
                            if rec["action"] == "preserve":
                                raise ValueError("Loss after unchanged state")
                            failure[
                                "whole" if rec["threshold"] is None else "regional"
                            ] += 1
    if dict(routes) != result["branches"]:
        raise ValueError("Branch counts differ")
    for mode, counts in totals.items():
        for name, count in counts.items():
            if result["table"]["all"][mode][name] != count:
                raise ValueError((mode, name, count))
    return dict(
        checked=sum(len(c) for c in totals.values()),
        first_losses=failure,
        task_pairs=per,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("summary", type=Path)
    args = p.parse_args()
    print(json.dumps(recount(args.runs, args.summary), indent=2))
