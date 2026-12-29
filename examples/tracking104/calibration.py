"""Secondary analysis of recorded development probes, never used for selection."""

from collections import Counter
from functools import partial
from pathlib import Path
import argparse
import json

from audit_study import verify_records, require
from study import inputs, compare
from origami.unified.shared import _compare


def agreement(rows, development):
    """Cross-tabulate proxy and generated outcomes on distinct adapters only."""
    seen = {}
    answers, regressions, baseline_check = Counter(), Counter(), Counter()
    for row in rows.values():
        r = row["result"]
        trace = r["trace"]
        old = set(r["previous_skills"])
        for e in trace["rounds"]:
            window = e["window"]
            probe = window["samples"][window["local"] - 1]["values"]
            baseline = window["reference"]["values"]
            record = (probe, e["outputs"], baseline, trace["start"])
            if e["identifier"] in seen:
                require(
                    record == seen[e["identifier"]], "inconsistent repeated checkpoint"
                )
                continue
            seen[e["identifier"]] = record
            for k, cases in development.items():
                grade = partial(compare, k)
                before = _compare(cases, trace["start"][k], grade)
                after = _compare(cases, e["outputs"][k], grade)
                for (start, _), (end, _), was, now in zip(
                    baseline[k], probe[k], before, after, strict=True
                ):
                    answers[flag(end > 0, now)] += 1
                    if k in old:
                        regressions[flag(start > 0 and end <= 0, was and not now)] += 1
                        # Post-hoc sensitivity only. Hold each nominee fixed and
                        # substitute the parent's actual graded response for its sign.
                        baseline_check[flag(was and end <= 0, was and not now)] += 1
    return dict(
        distinct_nominees=len(seen),
        answer=dict(answers),
        old_loss=dict(regressions),
        observed_baseline=dict(baseline_check),
    )


def flag(predicted, actual):
    if actual:
        return "detected" if predicted else "missed"
    return "false_alarm" if predicted else "correct_negative"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    records, _, _ = verify_records(args.old, args.root)
    print(json.dumps(agreement(records, inputs(args.root)["development"]), indent=2))
