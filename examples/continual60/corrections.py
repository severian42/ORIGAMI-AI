"""Learn a local support desk's queue codes from checked corrections. No live writes."""

import argparse
import json
from pathlib import Path

from origami import EvolveJob


def log_entries():
    # Historical predictions are deliberately ignored when constructing targets.
    for role, letters in (
        ("protected", "AB"),
        ("teach", "CDEFGH"),
        ("practice", "IJKL"),
        ("dev", "MNO"),
        ("probe", "PQRST"),
        ("test", "UVWXYZ"),
    ):
        for letter in letters:
            item = dict(skill="route", role=role, group=f"case-{letter}")
            a, b = "Billing", "Returns"
            if role == "protected":
                item.update(
                    skill=None,
                    case=dict(prompt=f"ID: {letter}\nCopy:", verified_answer=letter),
                    counterfactual=dict(
                        prompt=f"ID: {letter}1\nCopy:", verified_answer=letter + "1"
                    ),
                )
            elif role == "probe":
                item.update(old=a, new=b, ticket=letter)
            else:

                def record(old, new):
                    label = "Reassigned to" if role == "test" else "Now with"
                    return dict(
                        prompt=f"Case {letter}. Previously {old}. {label} {new}.\nQueue:",
                        verified_answer=code(new),
                        model_guess=code(old),
                    )

                item.update(case=record(a, b), counterfactual=record(b, a))
            yield item


def code(team):
    return {"Billing": "B7", "Returns": "R3"}[team]


def variations(item):
    for change, extra, target in (
        ("base", "", item["new"]),
        ("same", " Closed yesterday.", item["new"]),
        ("flip", "", item["old"]),
    ):
        yield dict(
            change=change,
            prompt=f"Case {item['ticket']}.{extra} Team {target} owns it.\nQueue:",
            answer=code(target),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    a = parser.parse_args()
    job = EvolveJob.from_feedback(
        log_entries(),
        kinds={"route": "exact"},
        probe=variations,
        settings={"tokens": 6, "steps": 14, "review_budget": 2},
    )
    job.save(a.file)
    print(json.dumps(job.inspect(), indent=2))


if __name__ == "__main__":
    main()
