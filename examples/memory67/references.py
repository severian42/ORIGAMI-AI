"""Exploratory comparators. Never used to choose a training policy."""

from pathlib import Path
from collections import Counter
from math import log, sqrt
from time import perf_counter as timer
import re, json, sys
import numpy as np


def text_model(pairs):
    def extract(t):
        s = " " + re.sub(r"\s+", " ", t.casefold()) + " "
        return Counter([s[i : i + w] for w in (3, 4, 5) for i in range(len(s) - w + 1)])

    df = Counter()
    for p in pairs:
        for t in p:
            df.update(extract(t).keys())

    def embed(t):
        e = {
            s: (1 + log(v)) * (1 + log((2 * len(pairs) + 1) / (1 + df[s])))
            for s, v in extract(t).items()
            if s in df
        }
        length = sqrt(sum(v * v for v in e.values())) or 1
        return {s: v / length for s, v in e.items()}

    centers = [Counter(), Counter()]
    for p in pairs:
        for c, t in zip(centers, p):
            c.update(embed(t))
    norm = [sqrt(sum(v * v for v in c.values())) or 1 for c in centers]

    def score(t):
        x = embed(t)
        a, b = [sum(v * c[s] for s, v in x.items()) / z for c, z in zip(centers, norm)]
        return a - b

    return score


def symbolic(rows):
    # Privileged structure. Desk and weight can be parsed, direction of the
    # monotone scale is known. Read only the cutoff learned in 6.6 capture.
    rules = {
        r["capture"]["reference"]: (r["capture"]["limits"]["weight"], r["rule"][2])
        for r in rows
    }

    def score(t):
        (name,) = [
            name
            for name in rules
            if name in t.split() or re.search(r"\b" + name + r"\b", t)
        ]
        (x,) = re.findall(r"\d+", t)
        value = int(x)
        minimum, up = rules[name]
        return (value if up else 16 - value) - minimum + 0.5

    return score


def report(method, lessons, test):
    xs = [p for r in lessons for p in r["pairs"]]
    start = timer()
    score = method(lessons if method == symbolic else xs)
    fitted = timer()
    z = np.array([score(q) for g in test for p in g for q in p]).reshape(-1, 2)
    stop = timer()
    ok = z * [1, -1] > 0
    return dict(
        final_pairs=int(ok.all(axis=1).sum()),
        items=int(ok.sum()),
        fit=fitted - start,
        evaluate=stop - fitted,
        margins=z.tolist(),
    )


def main(panels, results):
    dest = Path(results)
    overall = {}
    for family in ("bank", "clinc", "rules"):
        for i in range(1, 5):
            name = family + str(i)
            train = json.loads((Path(panels) / (name + ".json")).read_text())
            audit = json.loads((Path(panels) / (name + "-audit.json")).read_text())
            controls = dict(text=report(text_model, train, audit))
            if family == "rules":
                controls["symbolic"] = report(symbolic, train, audit)
                assert controls["symbolic"]["final_pairs"] == 80
                for model in ("qwen", "smol"):
                    for seed in (6701, 6702):
                        raw = json.loads(
                            (dest / model / f"{name}-{seed}.json").read_text()
                        )
                        for r in raw["runs"]:
                            panel = np.array(r["audit"][-1]).reshape(4, 5, 4, 2)
                            ok = (panel * [1, -1] > 0).all(axis=-1)
                            totals = overall.setdefault(
                                (model, r["mode"]), np.zeros((5, 4), int)
                            )
                            totals += ok.sum(axis=0)
            with (dest / (name + "-controls.json")).open("x") as f:
                json.dump(controls, f)
    with (dest / "distance.json").open("x") as f:
        json.dump({m + "-" + p: v.tolist() for (m, p), v in overall.items()}, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
