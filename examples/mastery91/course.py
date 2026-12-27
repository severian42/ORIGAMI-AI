"""Paired requests for a local settings assistant. All examples are artificial."""

from __future__ import annotations

import random
from origami import EvolveJob, compile_course

# Each setting defines an intent in two states. A separate source publishes
# which of two conflicting records is authoritative. No answer fields in input.
BASE = ("permission", ("yes", "no"), ("yes", "no"), ("yes", "no"), ("on", "off"))
PILOT = [
    (
        "badges",
        ("show", "hide"),
        ("display", "conceal"),
        ("visible", "hidden"),
        ("reveal", "suppress"),
    ),
    (
        "print",
        ("print", "skip"),
        ("produce", "cancel"),
        ("on", "off"),
        ("include", "omit"),
    ),
]
TASKS = [
    (
        "backups",
        ("enable", "disable"),
        ("start", "stop"),
        ("keep", "skip"),
        ("retain", "omit"),
    ),
    (
        "comments",
        ("allow", "block"),
        ("open", "close"),
        ("permit", "forbid"),
        ("accept", "reject"),
    ),
    (
        "receipts",
        ("send", "skip"),
        ("issue", "omit"),
        ("deliver", "suppress"),
        ("provide", "withhold"),
    ),
    (
        "sharing",
        ("publish", "restrict"),
        ("share", "hide"),
        ("public", "private"),
        ("disclose", "conceal"),
    ),
    (
        "sync",
        ("start", "stop"),
        ("activate", "pause"),
        ("on", "off"),
        ("resume", "halt"),
    ),
    (
        "guest",
        ("admit", "refuse"),
        ("accept", "reject"),
        ("welcome", "deny"),
        ("grant", "decline"),
    ),
    (
        "index",
        ("include", "exclude"),
        ("index", "ignore"),
        ("add", "skip"),
        ("list", "omit"),
    ),
    (
        "alerts",
        ("notify", "mute"),
        ("send", "silence"),
        ("on", "off"),
        ("announce", "suppress"),
    ),
]


def panel(task, group, variant=0, style=0):
    name, *options = task
    words = options[variant]
    rows = []
    for v in range(6):
        for polarity in range(2):
            a, b = words[polarity], words[1 - polarity]
            alias = options[(variant + 1) % 3][polarity]
            front, back = ("Current", "Old") if v == 4 else ("Old", "Current")
            line = [
                f"Request: {a}.",
                f"Please {alias}.",
                f"Theme: slate. Request: {a}.",
                f"Current: {a}. Old: {a}.",
                f"{front}: {a}. {back}: {b}.",
                f"{front}: {a}. {back}: {b}.",
            ][v]
            if style == 1:
                line = [
                    f"Decision: {a}.",
                    f"New preference: {alias}.",
                    f"Decision: {a}. Region: east.",
                    f"Old: {a}. Current: {a}.",
                    f"{front}: {a}. {back}: {b}.",
                    f"{front}: {a}. {back}: {b}.",
                ][v]
            if style == 3:
                line = [
                    f"Owner: {a}.",
                    f"Select {alias}.",
                    f"Theme blue. Owner: {a}.",
                    f"Old: {a}. Current: {a}.",
                    f"{front}: {a}. {back}: {b}.",
                    f"{front}: {a}. {back}: {b}.",
                ][v]
            if style == 4:
                line = [
                    f"Choice is {a}.",
                    f"Our request is {alias}.",
                    f"Theme: teal. Choice is {a}.",
                    f"Old: {a}. Current: {a}.",
                    f"{front}: {a}. {back}: {b}.",
                    f"{front}: {a}. {back}: {b}.",
                ][v]
            if style == 2:
                line = [
                    f"Please choose {a}.",
                    f"Owner asks to {alias}.",
                    f"Theme: lime. Please choose {a}.",
                    f"Current: {a}. Previous: {a}.",
                    f"{front}: {a}. {back}: {b}.",
                    f"{front}: {a}. {back}: {b}.",
                ][v]
            answer = ("yes", "no")[polarity ^ int(v == 5)]
            rows.append(
                dict(
                    prompt=f"{name} / {group}. {line}\nEnabled:",
                    answer=answer,
                    group=f"{name}-{group}-{v}",
                )
            )
    return rows


def lesson(seed=41, reverse=False, pilot=False, steps=32, rounds=3):
    jobs = PILOT if pilot else TASKS
    jobs = [BASE] + list(reversed(jobs) if reverse else jobs)
    raw = []
    for j in range(4):
        cases = [
            dict(prompt=f"Item: 23\nCopy: 23\nItem: {x}\nCopy:", answer=str(x))
            for x in (40 + 2 * j, 41 + 2 * j)
        ]
        raw.append(dict(skill=None, role="protected", group=f"safe-{j}", cases=cases))
    for task in jobs:
        name = task[0]
        for role, plans in [
            (
                "teach",
                [
                    (0, 0),
                    (1, 0),
                    (0, 1),
                    (1, 1),
                    (2, 1),
                    (2, 0),
                    (0, 4),
                    (1, 4),
                    (2, 4),
                ],
            ),
            ("practice", [(0, 0)]),
            ("dev", [(0, 3), (1, 3)]),
            ("test", [(0, 2), (1, 2)]),
        ]:
            for j, (variant, style) in enumerate(plans):
                label = {"teach": "L", "practice": "P", "dev": "D", "test": "Q"}[
                    role
                ] + str(j)
                examples = panel(task, label, variant, style)
                for i in range(0, len(examples), 2):
                    chunk = examples[i : i + 2]
                    cases = [
                        dict(prompt=r["prompt"], answer=r["answer"]) for r in chunk
                    ]
                    if role in ("teach", "practice"):
                        random.Random(name + label + str(i)).shuffle(cases)
                    raw.append(
                        dict(
                            skill=name, role=role, group=chunk[0]["group"], cases=cases
                        )
                    )
    built = compile_course(
        raw,
        kinds={t[0]: "exact" for t in jobs},
        settings=dict(
            seed=seed,
            rounds=rounds,
            steps=steps,
            batch=8,
            rank=8,
            depth=4,
            lr=0.0012,
            tokens=5,
            context=384,
            review_budget=0,
            min_accuracy=0.75,
            min_pairs=0.5,
            max_norm=0.20,
            max_harm=5,
            max_lost=0,
            seconds=1800,
            max_updates=len(jobs) * rounds * steps,
        ),
    )
    spec = built.spec
    for skill in spec["skills"][1:]:
        skill["depends"] = [BASE[0]]
    return EvolveJob(spec)
