"""Recompute aggregate counts and paired task bootstraps. No model or data needed."""

from pathlib import Path
import argparse, json
import numpy as np
from score import compare

FIELDS = "n correct pairs fix loss ties".split()


def check(b):
    if not b:
        raise ValueError("Inconsistent counts")


def table(t):
    return {k: [r[s] for s in FIELDS] for k, r in t.items()}


def extract(root):
    from data import load, verify_file

    path = root / "results" / "metrics.json"
    verify_file(path, load(root / "results" / "results.lock"))
    checks = load(root / "check.json")
    item = dict(fields=FIELDS, models={})
    for model, stats in load(path).items():
        review = load(root / "replay" / (model + ".json"))["qualification"]
        r = item["models"][model] = dict(
            width=stats["width"],
            passed=review["passed"],
            vetoes=review["reasons"],
            scalar=checks[model]["scalar"],
            max_residual=max(checks[model]["primal"].values()),
            profile=[
                {
                    k: run[k]
                    for k in (
                        "reads",
                        "seconds",
                        "tokens",
                        "wall",
                        "mlx_peak_gib",
                        "peak_swap_growth_gib",
                    )
                }
                for run in stats["runs"]
            ],
        )
        for label in ("prior", "heldout"):
            r[label] = table(stats[label]["history"])
        for label in ("proposals", "guarded"):
            q = stats[label]
            r[label] = dict(
                receipt=q["receipt"],
                cost=q["cost"],
                times=q["times"],
                contrast=q["contrast"],
                panels={
                    k: table(q[k]) for k in ("history", "changed", "novel", "intent")
                },
                families={k: table(v) for k, v in q["families"].items()},
            )
    return item


def decode(t):
    baseline = t["frozen"][1]
    output = {}
    for k, counts in t.items():
        n, h, p, f, l, a = counts
        check(all(type(v) is int and v >= 0 for v in counts))
        check(
            n == t["frozen"][0]
            and n % 2 == 0
            and h == baseline + f - l
            and h + a <= n
            and 2 * p <= h <= p + n // 2
            and f <= t["original"][3]
            and l <= t["original"][4]
        )
        output[k] = dict(zip(FIELDS, counts, strict=True), utility=f - 2 * l)
    return output


def recount(obj):
    check(obj["fields"] == FIELDS and set(obj["models"]) == {"inkling", "qwen"})
    for name, row in obj["models"].items():
        check(row["passed"] is False and row["vetoes"] and row["max_residual"] < 1e-6)
        for k in ["prior", "heldout"]:
            decode(row[k])
        for variant in ("proposals", "guarded"):
            r = row[variant]
            for k, t in r["panels"].items():
                decode(t)
                check(
                    t["primary"][0]
                    == dict(history=176, changed=264, novel=256, intent=240)[k]
                )
            history = r["panels"]["history"]
            check(
                history["original"][3:5] == ([11, 7] if name == "inkling" else [38, 48])
            )
            check(history["primary"][3:5] == [history["original"][3], 0])
            families = {k: decode(v) for k, v in r["families"].items()}
            check(len(families) == 18)
            for panel in ("novel", "intent"):
                group = [
                    g
                    for k, g in r["families"].items()
                    if k.startswith("intent") == (panel == "intent")
                ]
                for k, t in r["panels"][panel].items():
                    np.testing.assert_array_equal(
                        np.sum([g[k] for g in group], axis=0), t
                    )
            check(compare(families) == r["contrast"])
            print(name, variant, "unseen tasks, fixes and regressions")
            for k in ("original", "primary", "plain", "shuffle", "safe"):
                print(k, *np.sum([g[k][3:5] for g in r["families"].values()], axis=0))
            print(r["contrast"][0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.study:
        from data import write

        data = extract(args.study)
        recount(data)
        write(args.out, data)
    else:
        recount(
            json.loads(
                (
                    Path(__file__).resolve().parents[2] / "benchmarks/isolation111.json"
                ).read_text()
            )
        )
