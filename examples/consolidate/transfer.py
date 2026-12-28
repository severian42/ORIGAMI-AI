"""Retrospective stricter veto. Never alter an original decision or export a model."""

import argparse
from functools import partial
from pathlib import Path

from study import load, compare, save, POLICIES
from origami.unified.qualification import transfer_outcomes


def review(root):
    key = load(root / "answers.json")
    previous = load(root / "initial.json")
    checks = {k: partial(compare, k) for k in key}
    report = {}
    for policy in POLICIES:
        event = load(root / f"{policy}-811-2" / "outcome.json")["result"]
        old = set(previous["routed"])
        if event["lineage"]:
            old.add("calendar")
        report[policy] = transfer_outcomes(
            key,
            event["reference"],
            event["observation"],
            previous["routed"],
            checks,
            old,
        )
    save(root / "extra-veto.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    review(p.parse_args().root)
