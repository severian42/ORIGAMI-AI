"""Aggregate accuracy, gate, cost and ablation tables for a study directory."""

from data37 import read
from pathlib import Path
import argparse


def table(columns, rows):
    print("| " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * (len(columns) - 1))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def f(x):
    return f"{100*x:.2f}"


def show(root):
    d = read(root / "result.json")
    rows = []
    decision = []
    names = dict(paths="Routes", mrpc="MRPC", rte="RTE", sst2="SST-2")
    for k, v in d["cells"].items():
        a, t = k.split("-")
        label = ("Qwen3" if a == "q3" else "SmolLM3") + " · " + names[t]
        g = v["gate"]
        h = g["protected"]
        r = g["verification"]
        m = v["methods"]
        ordinary = "ordinary96" if "ordinary96" in m else "ordinary36"
        rows.append(
            [label, v["n"]]
            + [
                f(m[j]["after"] / m[j]["items"])
                for j in ("existing", ordinary, "proposal", "gated")
            ]
            + [
                m["proposal"]["rescued"],
                m["proposal"]["broken"],
                str(m["proposal"]["novel"]) + " / " + str(v["all_wrong"]),
            ]
        )
        source, paired, kind, *_ = v["recipe"]
        decision.append(
            [
                label,
                v["incumbent"],
                source + (" +" if paired else ""),
                kind,
                f(v["proposal_dev"] - v["existing_dev"]),
                f(r["gain"]),
                f"{r['p']:.3g}",
                str(h["broken"]) + " / " + str(h["before"]),
                ", ".join(g["reasons"]) or "accepted",
            ]
        )
    table(
        [
            "Challenge",
            "Sources",
            "Existing",
            "Conventional",
            "Proposed",
            "Gated",
            "Fixed",
            "Broke",
            "All missed, recovered / total",
        ],
        rows,
    )
    table(
        [
            "Task",
            "Incumbent",
            "Input",
            "Fit",
            "Dev Δ",
            "Verify Δ",
            "Sign p",
            "Guard losses",
            "Decision",
        ],
        decision,
    )
    summary = []
    for name, v in d["summary"].items():
        effect = d["effects"].get("proposal-" + name)
        diff = (
            "—"
            if effect is None
            else (
                f(effect["gain"]) + " [" + ", ".join(map(f, effect["interval"])) + "]"
            )
        )
        summary.append(
            [
                name,
                f(v["accuracy"]),
                f(v["complete"]),
                v["rescued"],
                v["broken"],
                v["novel"],
                diff,
            ]
        )
    table(
        [
            "Readout",
            "Individual %",
            "Both %",
            "Fixed",
            "Broke",
            "New",
            "Proposed minus row, pp [95%]",
        ],
        summary,
    )
    print("**Resources**\n")
    rows = []
    for m in ("q3", "s3"):
        info = read(root / m / "capture.json")
        stats = [s for v in info["files"].values() for s in v["stats"]]
        fit = [
            read(folder / "selection.json")
            for folder in sorted((root / "locked").glob(m + "-*"))
        ]
        rows.append(
            [
                "Qwen3" if m == "q3" else "SmolLM3",
                sum(v["prompts"] for v in stats),
                sum(v["tokens"] for v in stats),
                sum(v["positions"] for v in stats),
                round(info["elapsed"], 2),
                round(info["peak_bytes"] / 2**30, 2),
                round(sum(v["seconds"] for v in fit), 2),
                round(
                    sum(
                        v["searches"][k]["seconds"]
                        for v in fit
                        for k in ("probe", "aligned")
                    ),
                    3,
                ),
                round(
                    sum(
                        v["searches"][k]["seconds"]
                        for v in fit
                        for k in ("probe", "extra")
                    ),
                    3,
                ),
                round(1000 * sum(v["inference"]["test"]["proposal"] for v in fit), 2),
            ]
        )
    table(
        [
            "Model",
            "Prompts",
            "Tokens",
            "Padded",
            "Capture s",
            "Peak GiB",
            "All fits s",
            "Proposed s",
            "Conventional s",
            "Apply ms",
        ],
        rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    show(p.parse_args().root)
