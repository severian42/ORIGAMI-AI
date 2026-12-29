"""Recount the released aggregates, including the fresh qualification decision."""

import json
from pathlib import Path
from score import contrasts
from run import MODES


def require(v):
    if not v:
        raise ValueError("Inconsistent benchmark table")


def recount(d):
    for name, study in d.items():
        arms = study["arms"]
        require(set(arms) == set(MODES) | {"frozen"})
        for arm, summary in arms.items():
            a = summary["arrival_by_order"]
            require(
                len(a) == 20
                and all(len(o) == 10 and all(0 <= v <= 16 for v in o) for o in a)
            )
            require(
                sum(sum(o) for o in a)
                == summary["arrival_pairs"]
                == sum(r["arrival"] for r in summary["by_skill"].values())
            )
            require(sum(sum(o[:5]) for o in a) == summary["new_early"])
            require(sum(sum(o[5:]) for o in a) == summary["new_late"])
            if arm != "frozen":
                require(sum(summary["reasons"].values()) == 200)
                require(summary["cost"]["solves"] == 600)
                require(sum(summary["promotions"]) == summary["reasons"]["verified"])
            for region, n in [("desk", 3200), ("transfer", 480), ("clinc", 1600)]:
                r = summary[region]
                require(r["total"] == n and 0 <= r["free"] <= r["correct"] <= n * 2)
                require(
                    r["correct"] - arms["frozen"][region]["correct"]
                    == r["fixes"] - r["losses"]
                )
                require(r["pairs"] * 2 <= r["correct"] <= r["pairs"] + n)
        com = contrasts(arms)
        for k in com:
            for metric in ("early", "late", "passes"):
                require(com[k][metric] == study["comparisons"][k][metric])
        a, b = arms["adaptive"], arms["frozen"]
        require(a["cost"]["rows"] == arms["reset"]["cost"]["rows"])
        require(
            study["compounding"]
            == (
                all(com[k]["passes"] for k in ("fresh", "reset"))
                and not a["old_transitions_lost"]
                and a["transfer"]["pairs"] > b["transfer"]["pairs"]
                and a["clinc"]["correct"] >= b["clinc"]["correct"]
            )
        )
        panel = study["qualification"]
        regions = panel["scores"].values()
        fixes, losses = [
            sum(r["candidate"][k] for r in regions) for k in ("fixes", "losses")
        ]
        require(panel["pairs"] == 88 and len(panel["scores"]) == 11)
        require(
            all(
                s["candidate"]["correct"] - s["frozen"]["correct"]
                == s["candidate"]["fixes"] - s["candidate"]["losses"]
                for s in regions
            )
        )
        require(
            panel["passed"] == (not panel["reasons"])
            and (not losses or not panel["passed"])
        )
        print(
            name,
            "compounding",
            study["compounding"],
            "fresh fixes",
            fixes,
            "losses",
            losses,
            "allowed",
            panel["passed"],
        )


if __name__ == "__main__":
    recount(
        json.loads(
            (
                Path(__file__).resolve().parents[2] / "benchmarks/nexus11.json"
            ).read_text()
        )
    )
