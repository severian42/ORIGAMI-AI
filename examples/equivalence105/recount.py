"""Recalculate the predeclared comparison using public counts. No model required."""

from pathlib import Path
import json
from statistics import mean

HERE = Path(__file__).resolve().parents[2]
SEEDS = (1051, 1052, 1053)
MODES = ("validation_loss", "training_loss", "receiver")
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
            check(row["probe_positions"] > 0 and row["probe_rows"] > 0, "probe counts")
            check(
                all(
                    12 * i < step < 12 * (i + 1)
                    for i, step in enumerate(row["candidates"])
                ),
                "candidate timing",
            )
            fit.add(
                (
                    work["fit_positions"],
                    work["vocab_rows"],
                    row["probe_positions"],
                    row["probe_rows"],
                    row["receiver_positions"],
                )
            )
            proposal = totals(row["proposal"], parent)
            t = row["transitions"]
            check(
                0 < row["receiver_positions"] <= work["decode_positions"],
                "receiver budget",
            )
            check(
                sum(
                    t.get(a, 0)
                    for a in (
                        "retained",
                        "equivalent",
                        "forgotten",
                        "gained",
                        "unresolved",
                    )
                )
                == 280,
                "all answers",
            )
            check(
                t["complete"] == proposal[1] == start[1] + t["acquired"] - t["broken"],
                "family changes",
            )
            check(
                t.get("old_lost", 0) == proposal[2]
                and t.get("read_to_edit", 0) <= t.get("old_reversed", 0) <= proposal[2],
                "old reversals",
            )
            check(
                t.get("gained", 0) == sum(x["gained"] for x in row["proposal"].values())
                and t.get("forgotten", 0)
                == sum(x["lost"] for x in row["proposal"].values()),
                "answer changes",
            )
            kept = proposal if row["passed"] else start
            groups[mode].append(kept)
            print(key, row["selected"], row["passed"], *kept, sep=" | ")
        check(len(fit) == 1, "training budget")

    d = data["diagnostics"]
    err = d["errors"]
    for estimator in ("raw", "anchored", "receiver", "changed_text"):
        table = err[estimator]
        check(sum(table.values()) == 48 * d["distinct"], "old response coverage")
        check(
            table.get("detected", 0) + table.get("missed", 0)
            == sum(x.get("forgotten", 0) for x in d["skills"].values()),
            "actual losses",
        )
    check(
        sum(err["unqueried"].values()) + d["access"]["queried_old"]
        == 48 * d["distinct"],
        "access coverage",
    )
    print("Old answers on distinct nominees", d["distinct"], "models", err)
    answer = {}
    for control in ("validation_loss", "training_loss"):
        paired = list(zip(groups["receiver"], groups[control], strict=True))
        delta = [a[1] - b[1] for a, b in paired]
        win = (
            mean(delta) >= 1
            and sum(d > 0 for d in delta) >= 2
            and all(a[2] == 0 for a, _ in paired)
            and sum(a[3] > start[3] for a, _ in paired) >= 2
        )
        print("Receiver minus", control, delta, "met all criteria", win)
        answer[control] = (delta, win)
    absolute = data["minimum"]
    diff = []
    for i, seed in enumerate(SEEDS):
        v = absolute["orders"][str(seed)]
        x = groups["receiver"][i]
        if v["reused"]:
            control = data["runs"][f"{seed}-validation_loss"]
            check(
                v["step"] == control["selected"]
                and v["passed"] == control["passed"]
                and v["families"] == groups["validation_loss"][i][1],
                "reuse",
            )
        if not v["passed"]:
            check(v["families"] == start[1] and not v["old_lost"], "fallback")
        diff.append(x[1] - v["families"])
    win = (
        mean(diff) >= 1
        and sum(d > 0 for d in diff) >= 2
        and all(x[2] == 0 for x in groups["receiver"])
        and sum(x[3] > start[3] for x in groups["receiver"]) >= 2
    )
    check(absolute["win"] == win and absolute["delta"] == diff, "absolute comparison")
    print("Receiver minus absolute validation minimum", diff, "met all criteria", win)
    return answer


if __name__ == "__main__":
    recount(json.loads((HERE / "benchmarks/equivalence105.json").read_text()))
