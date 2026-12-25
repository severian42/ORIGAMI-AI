"""Summarize paired diagnostic predictions, including model-specific counts."""

from pathlib import Path
from collections import Counter, defaultdict
import argparse, json
from tasks import make
from transfer import novel
from report import tally


def summarize(paths):
    totals = defaultdict(Counter)
    ancestral = {}
    costs = Counter()
    for path in paths:
        d = json.loads(path.read_text())
        costs.update(d["work"])
        costs["seconds"] += d["elapsed"]
        stages = d["results"]
        ancestral[path.stem] = [x["chain"]["source"] for x in stages.values()]
        for i, s in enumerate(make()["skills"][3:], 3):
            methods = stages[s["name"]]
            for method, values in methods.items():
                for panel, rows in (("extra", novel(i)), ("test", s["test"])):
                    a = values[panel]
                    c, flags = tally(rows, a["outputs"])
                    if flags != a["flags"] or c["pairs"] != a["both"]:
                        raise ValueError("Independent check failed")
                    for key in ("all", path.stem.split("-")[0], s["name"]):
                        totals[f"{key}/{panel}/{method}"].update(c)
    return {"ancestry": ancestral, "totals": totals, "costs": costs}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    print(json.dumps(summarize(p.parse_args().files), indent=2))
