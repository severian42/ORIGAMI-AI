"""After scoring only, separate response losses by presentation and action type."""

from collections import Counter
from pathlib import Path
import argparse
import json

from audit_study import require
from study import ALL, SEEDS, compare, digest, load


def diagnose(root):
    summary = load(root / "summary.json")
    cold = load(root / "cold.json")
    require(
        digest(root / "outside.json") == load(root / "inputs.lock")["outside.json"],
        "outside key",
    )
    key = load(root / "outside.json")
    changes = Counter()
    cases = set()
    profiles = {}
    for seed in SEEDS:
        name = f"{seed}-relational"
        f = root / name / "record.json"
        require(digest(f) == cold["records"][name], "changed record")
        row = load(f)
        data = row["result"]
        kept = data["observation"] if row["bundle"] else data["reference"]
        counts = Counter()
        for skill in ALL[:-1]:
            for i, (request, before, after) in enumerate(
                zip(key[skill], data["reference"][skill], kept[skill], strict=True)
            ):
                expected = request["answer"]
                if not compare(skill, expected, before):
                    continue
                view = "familiar" if i % 4 < 2 else "alternate"
                counts[f"{view}_reference"] += 1
                if compare(skill, expected, after):
                    continue
                counts[f"{view}_lost"] += 1
                cases.add((skill, i))
                changes[skill] += 1
                if (
                    expected.endswith(".show()")
                    and after
                    and after.endswith(".update()")
                ):
                    counts["lookup_to_edit"] += 1
                elif (
                    expected.endswith(".update()")
                    and after
                    and after.endswith(".show()")
                ):
                    counts["edit_to_lookup"] += 1
        require(
            counts["familiar_lost"] + counts["alternate_lost"]
            == summary["arms"][name]["retained"]["old_lost"],
            "old losses",
        )
        profiles[seed] = dict(counts)
    return dict(
        profiles=profiles, by_skill=dict(changes), distinct_lost_inputs=len(cases)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(json.dumps(diagnose(p.parse_args().root), indent=2))
