"""Synthetic supervised micro-skills with different fields, decisions and wording."""

import random
from itertools import product
from origami.evolve import ProbeSpace, RSI, starter

PILOT = ("Build", "old latest expected", "pass fail", 1)
DEVELOP = [
    ("Mailbox", "archive today forecast", "full empty", 1),
    ("Panel", "left center right", "on off", 3),
    ("Shipment", "scan plan history", "late early", 0),
    ("Concert", "first second final", "live recorded", 2),
]
TRANSFER = [
    ("Studio", "raw export backup", "muted audible", 2),
    ("Library", "north east west", "open closed", 3),
    ("Recipe", "oven timer light", "hot cold", 0),
    ("Gallery", "previous current next", "public private", 1),
    ("Document", "author editor reader", "accept reject", 4),
    ("Garden", "bed pot lawn", "wet dry", 5),
]


def decision(rule, x):
    if rule < 3:
        return x[rule]
    if rule == 3:
        return sum(x) >= 2
    if rule == 4:
        return sum(x) == 1 or sum(x) == 3
    return x[0] if x[0] == x[2] else not x[1]


def make(skill, split_seed=902):
    name, fields, states, rule = skill
    fields = fields.split()
    states = states.split()
    rng = random.Random(name + str(split_seed))
    cases = {}
    # Eight possible configurations, reduced to four orbits under simultaneous reversal.
    universe = list(product([False, True], repeat=3))[:4]

    def rows(split, offset, count, kind):
        result = []
        for j in range(count):
            i = offset + j
            if kind == "teach":
                x = universe[0]
            elif kind == "pool":
                x = universe[0 if j % 2 == 0 else 1 + (j // 2) % 3]
            else:
                x = universe[j % 4]
            if rng.randrange(2):
                x = tuple(not bit for bit in x)
            pair = f"{split}-{j}"
            if kind == "pool":
                cases[pair] = x
            for v in (x, tuple(not b for b in x)):
                facts = ", ".join(f"{f}={states[int(b)]}" for f, b in zip(fields, v))
                description = (
                    f"{name} {i} | {facts}"
                    if kind != "test"
                    else f"{name} record {i}: {facts}."
                )
                q = f"{description}\nCode: "
                result.append(
                    dict(prompt=q, answer="A" if decision(rule, v) else "B", pair=pair)
                )
        return result

    # Copy held-apart protected examples from the bundled lesson.
    old = starter()

    def prior(split):
        return {k: v[:6] for k, v in old[split].items() if k in ("reasoning", "coding")}

    lesson = dict(
        lessons=rows("seed", 100, 4, "teach"),
        discover=rows("practice", 200, 12, "pool"),
        calibration=rows("cal", 300, 6, "cal"),
        anchors=old["anchors"],
        validation=dict(target=rows("valid", 400, 8, "valid"), **prior("validation")),
        test=dict(target=rows("test", 500, 12, "test"), **prior("test")),
        settings=dict(
            scoped=True,
            steps=18,
            rounds=3,
            candidates=0,
            stop="line",
            tokens=6,
            depth=4,
            rank=8,
            batch=8,
            lr=0.00075,
            step_projection=True,
            preserve_target=True,
            rehearsal="adaptive",
        ),
    )
    rules = [lambda x, j=i: decision(j, x) for i in range(6)]
    return RSI(lesson), ProbeSpace.from_rules(cases, rules)
