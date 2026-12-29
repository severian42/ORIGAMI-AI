"""Post-score, four-way application checks. Never load this from the trainer."""

from collections import Counter
from functools import partial
from pathlib import Path
import argparse
import json

from audit_study import verify_records, require
from study import load, compare, digest
from origami.unified import receiver_family
from origami.unified.tracking import trajectory


def compare_panel(key, parent, after, old):
    stats = Counter()
    skills = {}
    detail = []
    for k, rows in key.items():
        counts = Counter()
        for offset in range(0, len(rows), 4):
            span = slice(offset, offset + 4)
            references = [r["answer"] for r in rows[span]]
            audit = receiver_family(
                references, parent[k][span], after[k][span], partial(compare, k)
            )
            counts.update(audit["changes"])
            counts["complete"] += audit["complete_after"]
            counts["broken"] += audit["complete_before"] and not audit["complete_after"]
            counts["acquired"] += (
                audit["complete_after"] and not audit["complete_before"]
            )
            for j, c in enumerate(audit["changes"]):
                if c != "forgotten":
                    continue
                reason = (
                    "reversed"
                    if j in audit["reversed"]
                    else "ambiguous" if j in audit["ambiguous"] else "other"
                )
                counts[reason] += 1
                if k in old:
                    stats["old_lost"] += 1
                    stats["old_" + reason] += 1
                    if references[j].endswith(".show()") and after[k][
                        offset + j
                    ] == references[j].replace(".show()", ".update()"):
                        stats["read_to_edit"] += 1
                detail.append(
                    dict(skill=k, family=offset // 4, request=j, reason=reason)
                )
        skills[k] = dict(counts)
        stats.update(counts)
    return dict(counts=dict(stats), skills=skills, losses=detail)


def check(old, root):
    expected = load(root / "summary.json")
    rows, _, obs = verify_records(old, root)
    seal = load(root / "cold.json")
    require(
        seal["records"] == {k: digest(root / k / "record.json") for k in rows},
        "records changed",
    )
    require(
        digest(root / "outside.json") == load(root / "inputs.lock")["outside.json"],
        "answer key",
    )
    key = load(root / "outside.json")
    require(
        obs == {k: [row["prompt"] for row in v] for k, v in key.items()}, "alignment"
    )
    parent = seal["verified"]["parent"]["answers"]
    out = {}
    for k, row in rows.items():
        r = row["result"]
        answer = r["observation"]
        require(parent == r["reference"], "parent")
        if row["bundle"]:
            require(answer == seal["verified"][k]["answers"], "cold")
        arm = expected["arms"][k]
        require(arm["passed"] == bool(row["bundle"]), "qualification")
        old_skills = set(r["previous_skills"])
        audit = compare_panel(key, parent, answer, old_skills)
        counts = Counter(audit["counts"])
        # If the stricter cross-check differs from single-reference scoring, stop.
        for name, field in (
            ("old_lost", "old_lost"),
            ("complete", "families"),
            ("gained", "gained"),
            ("forgotten", "lost"),
        ):
            require(counts[name] == arm["proposal"][field], "four-way comparison")
        require(
            counts["complete"] - counts["acquired"] + counts["broken"]
            == expected["parent"]["families"],
            "family conservation",
        )
        one = next(v for v in trajectory(r) if v["selected"])
        audit.update(
            passed=r["passed"],
            estimated=one["old_lost"],
            observed=one["generated_old_lost"],
        )
        out[k] = audit
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
