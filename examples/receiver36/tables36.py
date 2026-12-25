"""Print disclosure-safe aggregate tables from a local study result."""

from pathlib import Path
import json, argparse

NAMES = {
    "adaptive": "Adaptive, full budget",
    "early": "Adaptive, early exit",
    "conventional": "Conventional selector",
    "interaction": "Conventional plus products",
    "no_residual": "Same gates, no residual",
    "ungated": "Same menu, no gates",
    "shifted": "Mismatched correction fit",
    "plain": "Plain training with fallback",
    "preserve": "Original response",
    "pool": "Aligned logit average",
    "frozen": "Frozen calibration",
}
ORDER = (
    "preserve",
    "pool",
    "plain",
    "conventional",
    "interaction",
    "no_residual",
    "shifted",
    "ungated",
    "frozen",
    "early",
    "adaptive",
)
MODELS = {"s3": "SmolLM3", "q3": "Qwen3"}
TASKS = {"paths": "paths", "sst2": "SST-2", "mrpc": "MRPC", "rte": "RTE"}


def fmt(x):
    return f"{100*x:.2f}"


def interval(v):
    return "[" + ", ".join(fmt(x) for x in v) + "]"


def table(columns, rows):
    print("| " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * (len(columns) - 1))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def show(d):
    s = d["summary"]
    print("## Generalization by task\n")
    print(
        "Mean individual accuracy in percent across three seeds. Each source has two orientations. The last column uses the best test-scoring action among the eligible development leaders per seed. It is a hindsight reference.\n"
    )
    rows = []
    effects = []
    for model in ("q3", "s3"):
        for task in TASKS:
            cell = d["cells"][model + "-" + task]
            name = MODELS[model] + " · " + TASKS[task]
            x = cell["methods"]
            v = x["adaptive"]
            rows.append(
                [name]
                + [
                    fmt(x[j]["item"])
                    for j in (
                        "preserve",
                        "plain",
                        "conventional",
                        "interaction",
                        "frozen",
                        "adaptive",
                    )
                ]
                + [fmt(cell["ceiling"])]
            )
            effects.append(
                [
                    name,
                    cell["n"],
                    cell["groups"],
                    ", ".join(fmt(t) for t in v["seeds"]),
                    fmt(v["item"] - x["conventional"]["item"]),
                    interval(x["conventional"]["interval"]),
                    cell["hits"],
                ]
            )
    table(
        [
            "Task",
            "Original",
            "Plain",
            "Conventional",
            "Products",
            "Frozen search",
            "Adaptive",
            "Hindsight",
        ],
        rows,
    )
    print("## What each comparison cost\n")
    print(
        "Accuracy is an equal-weight mean over eight model and task combinations. Differences are full-budget adaptive minus the indicated row in percentage points. Intervals are paired 95% bootstrap intervals. Updates and held-out protection vetoes are totals across 24 jobs. Columns share trajectories.\n"
    )
    table(
        [
            "Method",
            "Individual %",
            "Both %",
            "Difference",
            "Interval",
            "Updates",
            "Vetoes",
        ],
        [
            [
                NAMES[k],
                fmt(s[k]["item"]),
                fmt(s[k]["pair"]),
                fmt(s[k]["delta"]),
                interval(s[k]["interval"]),
                s[k]["updates"],
                s[k]["veto"],
            ]
            for k in ORDER
        ],
    )
    print(
        "Mean seconds per job. Fit includes setup, probes, training where requested and observation of available development checkpoints. Select times include policy computation and checks on the recorded arrays. Read is one selected test pass, audit is the separate protected check. These are reconstructed single-policy costs with shared prefixes charged per policy. Numerical spot checks and cache sharing affect timing.\n"
    )
    table(
        [
            "Method",
            "Fit (s)",
            "Select (ms)",
            "Read (s)",
            "Audit (s)",
            "Preserve",
            "Calibrate",
            "Train",
        ],
        [
            [
                NAMES[k],
                round(s[k]["seconds"], 2),
                round(1000 * s[k]["select"], 2),
                round(s[k]["read"], 2),
                round(s[k]["audit"], 2),
                *[s[k]["actions"][j] for j in ("preserve", "calibrate", "train")],
            ]
            for k in ORDER
        ],
    )
    print("## Paired effects and seed variation\n")
    print(
        "The three adaptive accuracies are for seeds 3601, 3607 and 3613. The difference is against the conventional selector in percentage points. Hits count matches to the hindsight ceiling including ties, out of three. Frozen outcomes can repeat exactly.\n"
    )
    table(
        [
            "Task",
            "Sources",
            "Clusters",
            "Adaptive % by seed",
            "Difference",
            "Interval",
            "Hits",
        ],
        effects,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    show(json.loads(p.parse_args().results.read_text()))
