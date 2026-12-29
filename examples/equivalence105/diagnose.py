"""Separate measurement from prediction on distinct, fully decoded development nominees."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path

from origami.unified.equivalence import anchors, receiver_change, select
from origami.unified.tracking import assess, priority
from audit_study import verify_records, require
from study import compare, inputs


def flag(alert, actual):
    if actual:
        return "detected" if alert else "missed"
    return "false_alarm" if alert else "correct_negative"


def agreement(records, development, *, retrospective=False):
    """Replay 6 adaptive queries. Retrospective use needs full outputs of each nominee."""
    seen = {}
    errors = {
        k: Counter()
        for k in ("raw", "anchored", "receiver", "changed_text", "unqueried")
    }
    skills = defaultdict(Counter)
    fixes = Counter()
    random_expected = 0.0
    for row in records.values():
        report = row["result"]
        trace = report["trace"]
        old = set(report["previous_skills"])
        checks = {k: partial(compare, k) for k in development}
        actual = anchors(development, checks, trace["start"])
        protected = sum(sum(actual[k]) for k in old)
        for e in trace["rounds"]:
            w = e["window"]
            candidate = w["samples"][w["local"] - 1]
            ref = w["reference"]
            token = e["identifier"]
            record = (ref, candidate, e["outputs"], trace["start"])
            if token in seen:
                require(record == seen[token], "duplicate adapter outputs")
                continue
            seen[token] = record
            requests = select(dict(ref, accepted=actual), candidate, old, 6)
            if not retrospective:
                require(
                    requests
                    == [(q["skill"], q["index"]) for q in candidate["queries"]],
                    "recorded access",
                )
            for k in sorted(old):
                for i, case in enumerate(development[k]):
                    before = trace["start"][k][i]
                    after = e["outputs"][k][i]
                    status = receiver_change(case["answer"], before, after, checks[k])
                    lost = status == "forgotten"
                    skills[k][status] += 1
                    a = ref["values"][k][i][0]
                    b = candidate["values"][k][i][0]
                    checked = (k, i) in requests
                    alert = actual[k][i] and b <= 0
                    errors["raw"][flag(a > 0 and b <= 0, lost)] += 1
                    errors["anchored"][flag(alert, lost)] += 1
                    errors["changed_text"][
                        flag(actual[k][i] and before != after, lost)
                    ] += 1
                    errors["receiver"][flag(lost if checked else alert, lost)] += 1
                    if not checked:
                        errors["unqueried"][flag(alert, lost)] += 1
                    else:
                        fixes["queried_old"] += 1
                        fixes["direct_losses"] += lost
                        fixes["direct_equivalences"] += status == "equivalent"
                        fixes["corrected"] += alert != lost
                    if alert != lost:
                        random_expected += min(6 / protected, 1)

    def better(control):
        v = errors["receiver"]
        u = errors[control]
        return (
            v["missed"] <= u["missed"]
            and v["missed"] + v["false_alarm"] < u["missed"] + u["false_alarm"]
        )

    return dict(
        distinct=len(seen),
        queries=len(seen) * 6,
        skills=dict(skills),
        errors=errors,
        access=fixes,
        random_expected=random_expected,
        win=better("raw") and better("anchored"),
    )


def ablate(report):
    """Remove acquisitions first, then the parent grades. No invented outside scores."""
    result = {}
    for epoch in report["trace"]["rounds"]:
        w = epoch["window"]

        def pick(reference, queries):
            scores = []
            for sample, read in zip(w["samples"], w["readings"], strict=True):
                base = dict(w["reference"])
                case = dict(sample)
                if not queries:
                    case.pop("queries")
                if not reference:
                    base.pop("accepted")
                row = assess(base, case, set(report["previous_skills"]), read["loss"])
                scores.append(priority("receiver", row))
            return w["step"] - w["local"] + scores.index(max(scores)) + 1

        for name, x, y in (
            ("raw", False, False),
            ("anchored", True, False),
            ("receiver", True, True),
        ):
            result.setdefault(name, []).append(pick(x, y))
    return result


def diagnose(old, root):
    records, _, _ = verify_records(old, root)
    out = agreement(records, inputs(root)["development"])
    out["nominations"] = {
        m: ablate(r["result"]) for m, r in records.items() if m.endswith("-receiver")
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    print(json.dumps(diagnose(**vars(p.parse_args())), indent=2))
