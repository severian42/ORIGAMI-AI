"""Recalculate the predeclared comparison using public counts. No model required."""

from pathlib import Path
import json
from statistics import mean

HERE = Path(__file__).resolve().parents[2]
SEEDS = (1031, 1032, 1033)
MODES = ("epoch", "loss", "adaptive")
SKILLS = {"python", "calls", "svg", "record", "calendar", "todo", "reminder"}


def check(ok, field):
    if not ok:
        raise ValueError(f"Inconsistent aggregate — {field}")


def totals(bank, parent):
    check(set(bank) == SKILLS, "skill set")
    for skill, row in bank.items():
        n, groups, gains, losses = (
            row[key] for key in ("correct", "families", "gained", "lost")
        )
        before = parent[skill]["correct"]
        check(
            all(type(v) is int for v in (n, groups, gains, losses))
            and 0 <= groups <= 10
            and 4 * groups <= n <= 30 + groups
            and 0 <= losses <= before
            and 0 <= gains <= 40 - before
            and n == before + gains - losses,
            skill,
        )
    return (
        sum(v["correct"] for v in bank.values()),
        sum(v["families"] for v in bank.values()),
        sum(v["lost"] for k, v in bank.items() if k != "reminder"),
        bank["reminder"]["families"],
    )


def recount(data):
    parent = data["parent"]
    start = totals(parent, parent)
    check(all(v["gained"] == v["lost"] == 0 for v in parent.values()), "parent")
    print("Parent", start[0], "answers,", start[1], "families")
    print(
        "run | step | export | retained answers | families | earlier losses | reminder families"
    )
    groups = {m: [] for m in MODES}
    for seed in SEEDS:
        fit = set()
        for mode in MODES:
            key = f"{seed}-{mode}"
            row = data["runs"][key]
            check(type(row["passed"]) is bool, "decision")
            check(
                row["selected"] in row["candidates"] and len(row["candidates"]) == 3,
                key,
            )
            work = row["work"]
            check(work["updates"] == 36, "training steps")
            fit.add((work["fit_positions"], work["vocab_rows"]))
            proposal = totals(row["proposal"], parent)
            kept = proposal if row["passed"] else start
            groups[mode].append(kept)
            print(key, row["selected"], row["passed"], *kept, sep=" | ")
        check(len(fit) == 1, "training budget")

    answer = {}
    for control in ("epoch", "loss"):
        paired = list(zip(groups["adaptive"], groups[control], strict=True))
        delta = [a[1] - b[1] for a, b in paired]
        win = (
            mean(delta) >= 1
            and sum(d > 0 for d in delta) >= 2
            and all(a[2] == 0 for a, _ in paired)
            and sum(a[3] > start[3] for a, _ in paired) >= 2
        )
        print("Adaptive minus", control, delta, "met all criteria", win)
        answer[control] = (delta, win)
    return answer


if __name__ == "__main__":
    recount(json.loads((HERE / "benchmarks/windows103.json").read_text()))
