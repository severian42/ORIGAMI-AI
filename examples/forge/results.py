"""Paired external assessment. Count deferrals as unsolved and report them separately."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np

from course import RULES, lesson, measure, STATES
from audit import external
from origami import LearningRuntime

MODES = ("reset", "weights", "experience", "both")
MODELS = ("qwen", "smol")


def stream(folder, tests, model, order, mode):
    key = f"{model}-{order}-{mode}"
    path = folder / key
    runtime = LearningRuntime("offline", directory=path, history=mode)
    course = lesson(41 if order == "f" else 173, order == "r")
    verified = runtime.verify(course)
    book = runtime.report()
    audit = json.loads((tests / (key + ".json")).read_text())
    if len(audit["baseline"]) != 16 or audit["baseline"] != audit["after"]:
        raise ValueError("Bypassed model changed")
    if verified != list(RULES)[:: 1 if order == "f" else -1]:
        raise ValueError("Wrong skill order")
    rows = []
    for j, e in enumerate(book["lessons"]):
        name = e["skill"]
        record = json.loads((path / (e["revision"] + ".json")).read_text())
        trial = audit["skills"][name]
        if (
            name != verified[j]
            or trial["active"] != e["approved"]
            or len(trial["flags"]) != 16
        ):
            raise ValueError("Unexpected external panel")
        outputs = trial["outputs"]
        targets = [label for _, label in external(name)]
        flags = [
            answer in STATES and measure(name, answer) == (target, "unspecified")
            for answer, target in zip(outputs, targets, strict=True)
        ]
        if (
            flags != trial["flags"]
            or trial["wrong"] != sum(x is not None for x in outputs) - sum(flags)
            or trial["pairs"] != sum(a and b for a, b in zip(flags[::2], flags[1::2]))
            or (not e["approved"] and any(x is not None for x in outputs))
            or set(book["active"])
            != {r["skill"] for r in book["lessons"] if r["approved"]}
            or record["work"]["updates"] != 96
        ):
            raise ValueError("Inconsistent study output, routing or training budget")
        expected = (
            dict(matched=e["total"], correct=e["after"], method=e["method"])
            if e["approved"]
            else None
        )
        if audit["retention"].get(name) != expected:
            raise ValueError("Missing or inconsistent qualification replay")
        traces = record["acquisition"]["trials"]
        training = record["training"]["rounds"]
        rows.append(
            dict(
                model=model,
                order=order,
                arm=mode,
                skill=name,
                stage=j + 1,
                revision=e["revision"],
                approved=e["approved"],
                method=e["method"],
                parent=bool(e["parent"]),
                probe_pairs=e["probe_pairs"],
                adaptive_choices=sum(
                    t["path"] is not None and not t["flags"][0] for t in traces
                ),
                changed_choices=sum(
                    t["action"] != "geometry" and not t["flags"][0] for t in traces
                ),
                practice_pairs=e["practice_pairs"],
                rehearsed_pairs=sum(len(g) for r in training for g in r["draws"]),
                dev_rounds=sum(r["promoted"] for r in training),
                correct=sum(trial["flags"]),
                pairs=trial["pairs"],
                wrong=trial["wrong"],
                abstain=trial["outputs"].count(None),
                forced_lost=trial["forced_lost"],
                qualification=e["after"],
                native=record["native"]["correct"],
                qualification_pairs=e["complete_pairs"],
                adverse=record["forced_loss"],
                reasons=e["reasons"],
                seconds=e["seconds"],
                work=e["work"],
            )
        )
    trained = json.loads((folder / (key + ".log")).read_text().splitlines()[-1])
    if trained["completed"] != len(RULES):
        raise ValueError("Incomplete stream")
    return rows, dict(
        training=trained["seconds"],
        audit=audit["elapsed"],
        base_copy=sum(a == str(i) for i, a in enumerate(audit["baseline"], 80)),
    )


def summarize(rows):
    totals = Counter()
    for r in rows:
        totals.update(
            {
                k: r[k]
                for k in [
                    "approved",
                    "parent",
                    "probe_pairs",
                    "practice_pairs",
                    "adaptive_choices",
                    "changed_choices",
                    "rehearsed_pairs",
                    "correct",
                    "pairs",
                    "wrong",
                    "abstain",
                    "forced_lost",
                    "native",
                    "qualification",
                ]
            }
        )
        if r["approved"]:
            totals["approved_" + r["method"]] += 1
        totals.update(r["work"])
    return dict(totals, n=len(rows), items=len(rows) * 16, pair_count=len(rows) * 8)


def compare(rows, a, b):
    def vector(arm):
        return np.array(
            [
                sum(r["pairs"] for r in rows if r["arm"] == arm and r["skill"] == k)
                for k in RULES
            ]
        )

    diff = vector(a) - vector(b)
    n = np.array(
        [sum(8 for r in rows if r["arm"] == a and r["skill"] == k) for k in RULES]
    )
    sample = np.random.default_rng(9011).integers(len(n), size=(10000, len(n)))
    bound = np.quantile(100 * diff[sample].sum(1) / n[sample].sum(1), [0.025, 0.975])
    return dict(
        extra=int(diff.sum()),
        points=round(100 * int(diff.sum()) / int(n.sum()), 2),
        interval=np.round(bound, 2).tolist(),
    )


def results(streams, tests):
    full = []
    cost = {}
    for model in MODELS:
        for order in ["f", "r"]:
            for mode in MODES:
                rows, work = stream(streams, tests, model, order, mode)
                full.extend(rows)
                cost[f"{model}-{order}-{mode}"] = work
    later = [r for r in full if r["stage"] > 2]

    def table(items):
        return {arm: summarize([r for r in items if r["arm"] == arm]) for arm in MODES}

    panels = {m: table([r for r in later if r["model"] == m]) for m in MODELS}
    pooled = table(later)
    effects = {
        a + "-" + b: compare(later, a, b)
        for a, b in [("both", "weights"), ("experience", "reset"), ("both", "reset")]
    }
    primary = effects["both-weights"]
    early = table([r for r in later if r["stage"] <= 5])
    late = table([r for r in later if r["stage"] > 5])

    def gap(table):
        return table["both"]["pairs"] - table["weights"]["pairs"]

    gates = dict(
        positive_models=all(
            gap(tab) > 0 and tab["experience"]["pairs"] > tab["reset"]["pairs"]
            for tab in panels.values()
        ),
        useful=primary["points"] >= 5,
        positive_interval=primary["interval"][0] > 0,
        no_extra_wrong=pooled["both"]["wrong"] <= pooled["weights"]["wrong"]
        and pooled["experience"]["wrong"] <= pooled["reset"]["wrong"],
        growing=gap(late) > gap(early),
        applied=pooled["both"]["parent"] > 0 and pooled["both"]["rehearsed_pairs"] > 0,
    )
    return dict(
        primary=pooled,
        models=panels,
        early=early,
        late=late,
        effects=effects,
        all_stages=table(full),
        necessary_conditions=gates,
        cost=cost,
        rows=full,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("streams", type=Path)
    parser.add_argument("audits", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    data = results(args.streams, args.audits)
    payload = json.dumps(data, indent=2, allow_nan=False)
    with args.dest.open("x", encoding="utf-8") as f:
        f.write(payload)
    print(
        json.dumps({k: data[k] for k in ("effects", "necessary_conditions")}, indent=2)
    )
