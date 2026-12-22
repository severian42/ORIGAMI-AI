"""Independently recount recorded outcomes using the original task definitions."""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from evolve_alerts import test_panel, transfer_panel
from evolve_local import final


def recount(folder, case):
    def read(name):
        return json.loads((folder / name).read_text())

    panel = {"inventory": final, "alerts": test_panel, "transfer": transfer_panel}[
        case
    ]()
    data = read("private-answers.json" if case == "inventory" else "private.json")
    report = read("report.json")
    for key, rows in panel.items():
        pairs = defaultdict(list)
        scores = []
        lost = gained = 0
        for row, x, y in zip(
            rows, data["before"][key], data["after"][key], strict=True
        ):
            a = row["answer"].strip()
            before, after = x == a, y == a
            lost += before and not after
            gained += after and not before
            scores.append((before, after))
            if "pair" in row:
                pairs[row["pair"]].append((before, after))
        if any(len(g) != 2 for g in pairs.values()):
            raise ValueError("Invalid challenge pair")
        actual = dict(
            n=len(scores),
            initial=sum(a for a, b in scores),
            correct=sum(b for a, b in scores),
            lost=lost,
            gained=gained,
            pairs=len(pairs),
            both=sum(all(b for a, b in g) for g in pairs.values()),
        )
        if any(report["audit"][key][k] != v for k, v in actual.items()):
            raise ValueError("Outcome mismatch for " + key)
    if report["accepted"] != any(folder.glob("*.safetensors")):
        raise ValueError("Check whether the export was allowed")
    print(folder.name, "recounted", sum(len(v) for v in panel.values()))
    return data["before"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["inventory", "alerts", "transfer"])
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    baseline = recount(args.folders[0], args.case)
    for f in args.folders[1:]:
        if recount(f, args.case) != baseline:
            raise ValueError("Inconsistent base predictions")
