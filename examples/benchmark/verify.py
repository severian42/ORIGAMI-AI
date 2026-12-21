"""Verify a local validation report against the pinned public rows, without running a model."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean


def _json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify(inputs, folder):
    import pyarrow.parquet as pq
    from origami.benchmark.data import FILES

    inputs, folder = Path(inputs), Path(folder)
    report = _json(folder / "report.json")
    pred = _json(folder / "predictions.json")
    cfg = _json(folder / "config.json")
    decision = _json(folder / "decisions.json")
    task = cfg["task"]

    def check(ok, where):
        if not ok:
            raise ValueError("Failed independent check " + where)

    check(not cfg["smoke"] and report["split"] == "validation", "full runs only")
    check(report["task"] == task and cfg["backend"] == report["backend"], "identity")
    check(
        report["selection"] == decision
        and decision["config_sha256"]
        == sha256((folder / "config.json").read_bytes()).hexdigest(),
        "decisions",
    )

    def load(split):
        name = f"data/{task}-{split}.parquet"
        file = inputs / name
        check(sha256(file.read_bytes()).hexdigest() == FILES[name], name)
        return pq.read_table(file).to_pylist()

    fit, validation = load("train"), load("validation")
    n = {"cb": 56, "copa": 100}[task]
    k = {"cb": 3, "copa": 2}[task]
    check(
        len(validation) == n and pred["idx"] == [r["idx"] for r in validation],
        "row ids",
    )
    y = [int(r["label"]) for r in validation]
    check(y == pred["gold"], "gold")
    check(
        not {r["premise"] for r in validation}.intersection(r["premise"] for r in fit),
        "premises",
    )
    check(
        sorted(cfg["fit_indices"] + cfg["dev_indices"]) == list(range(len(fit))),
        "partition",
    )
    votes = pred["predictions"]
    check(set(votes) == {"frozen", "ce", "consistency", "origami"}, "arms")
    for arm, methods in votes.items():
        decision_arm = decision["policies"][arm]
        policy = decision_arm["policy"]
        permitted = ["mean", "first"] + (
            [] if decision_arm["inverse_harms"] else ["inverse"]
        )
        check(
            policy == max(permitted, key=decision_arm["dev"].get),
            "development decision",
        )
        check(methods["selected"] == methods[policy], arm)
        check(
            set(methods)
            == {"first", "mean", "ridge", "inverse", "shuffled", "selected"},
            "controls",
        )
        for method, p in methods.items():
            check(
                len(p) == n and all(type(j) is int and j in range(k) for j in p),
                "predictions",
            )
            pairs = Counter(zip(p, y))
            correct = sum(pairs[j, j] for j in range(k))
            f1 = fmean(
                2 * pairs[j, j] / max(1, p.count(j) + y.count(j)) for j in range(k)
            )
            row = report["scores"][arm][method]
            check(
                row["total"] == n
                and row["correct"] == correct
                and isclose(row["accuracy"], correct / n)
                and isclose(row["macro_f1"], f1),
                arm + "/" + method,
            )
    for key, arms in [("conventional", ("ce", "consistency")), ("frozen", ("frozen",))]:
        a, b = max(
            ((a, b) for a in arms for b in ("first", "mean", "ridge")),
            key=lambda pair: decision["policies"][pair[0]]["dev"][pair[1]],
        )
        check(decision[key] == [a, b], key)
        c = report["comparisons"][key]
        diff = [
            int(t == v) - int(t == u)
            for t, v, u in zip(y, votes["origami"]["selected"], votes[a][b])
        ]
        check(
            diff.count(1) == c["fixes"]
            and diff.count(-1) == c["harms"]
            and isclose(sum(diff) / n, c["gain"]),
            "paired " + key,
        )
    print(report["backend"], task, n, "questions verified across 24 scoring paths")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    a = parser.parse_args()
    for run in a.runs:
        verify(a.inputs, run)
