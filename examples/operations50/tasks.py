"""Dispatch curriculum. No calls leave the simulator."""

import argparse, json, random
from pathlib import Path

SKILLS = (
    "syntax",
    "customer",
    "conditions",
    "correction",
    "ambiguity",
    "sequence",
    "composition",
    "handoff",
)
ROLES = {"teach": 6, "practice": 6, "dev": 4, "test": 8}


def pair(stage, a, b, i, hold):
    # Complementary requests share identifiers, never the outcome.
    if stage == 0:
        return [
            (f"{verb} the pickup for {a}.", op + " " + a)
            for verb, op in zip(
                ("Reserve", "Cancel") if hold else ("Book", "Drop"), ("book", "drop")
            )
        ]
    if stage == 1:
        return [
            (
                f"Clients {a} and {b}. "
                + ("Reserve a pickup for " if hold else "Book for ")
                + x
                + ".",
                "book " + x,
            )
            for x in (a, b)
        ]
    if stage == 2:
        return [
            (
                f"Customer {a}. "
                + (
                    "Reserve if signed off. Review "
                    if hold
                    else "Book only if approved. Status "
                )
                + s
                + ".",
                cmd,
            )
            for s, cmd in zip(("approved", "pending"), ("book " + a, "wait"))
        ]
    if stage == 3:
        return [
            (
                f"Old order for {a}. "
                + ("Replace the request. Move " if hold else "Correction. Reschedule ")
                + x
                + ".",
                "move " + x,
            )
            for x in (a, b)
        ]
    if stage == 4:
        return [
            (
                f"Customers {a} and {b}. "
                + ("Cancel pickup for " if hold else "Drop order for ")
                + x
                + ".",
                cmd,
            )
            for x, cmd in ((a, "drop " + a), ("unknown", "ask"))
        ]
    if stage == 5:
        return [
            (
                ("Cancel" if hold else "Drop")
                + f" {x} then "
                + ("reserve" if hold else "book")
                + f" {y}.",
                f"drop {x};book {y}",
            )
            for x, y in ((a, b), (b, a))
        ]
    if stage == 6:
        return [
            (
                f"Switch order from {a} to {b}. "
                + ("Replacement review " if hold else "Approval status ")
                + s
                + ".",
                cmd,
            )
            for s, cmd in (("approved", f"drop {a};book {b}"), ("pending", "wait"))
        ]
    return [
        (
            f"Dispatch desk {a}. "
            + ("Only newest request counts. " if hold else "Use the latest ticket. ")
            + f"New owner {x}. Transfer the pickup.",
            cmd,
        )
        for x, cmd in ((b, f"drop {a};book {b}"), ("unknown", "ask"))
    ]


def make(seed=42, mode="study", pilot=False):
    rng = random.Random(6141 if not pilot else 903)
    plan = []
    for j, name in enumerate(SKILLS):
        skill = dict(name=name, verifier="pickup")
        for role, n in ROLES.items():
            chars = {
                "teach": "ABCDEF",
                "practice": "GHIJKL",
                "dev": "MNOP",
                "test": "QRSTUVWX",
            }[role]
            if pilot:
                chars = chars.lower().replace("q", "y").upper()
            seq = rng.sample(list(chars), len(chars))
            rows = []
            for i in range(n):
                a, b = seq[i], seq[(i + 1) % n]
                group = f"{name}-{role}-{i}"
                identifier = (
                    {"teach": 100, "practice": 200, "dev": 300, "test": 400}[role]
                    + 10 * j
                    + i
                )
                cases = pair(j, a, b, i, role == "test")
                rng.shuffle(cases)
                for line, answer in cases:
                    prompt = (
                        "Pilot" if pilot else "Ticket"
                    ) + f" {identifier}. {line}\nAction:"
                    rows.append(dict(group=group, prompt=prompt, answer=answer))
            skill[role] = rows
        plan.append(skill)
    protected = []
    for j in range(5):
        for i in (0, 1):
            x = 2 * j + i
            protected.append(
                dict(
                    group=f"copy-{j}",
                    prompt=f"Item: 23\nCopy: 23\nItem: {40+x}\nCopy:",
                    answer=str(40 + x),
                )
            )
    return dict(
        schema="origami.job/1",
        settings=dict(
            seed=seed,
            mode=mode,
            tokens=8,
            steps=16,
            rounds=3,
            lr=0.001,
            min_accuracy=0.75,
            min_pairs=0.5,
        ),
        skills=plan,
        protected=protected,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", default="auto")
    a = p.parse_args()
    with a.file.open("x") as f:
        json.dump(make(a.seed, a.mode), f, indent=2)
