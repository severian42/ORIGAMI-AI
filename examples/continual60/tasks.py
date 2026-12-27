"""Nine local simulations. External prompts are built only by the replay process."""

import random
from origami import EvolveJob

NAMES = (
    "reservation",
    "recipient",
    "permission",
    "invoice",
    "shipping",
    "revision",
    "unary",
    "pipeline",
    "branch",
)
SPLITS = {"teach": 6, "practice": 4, "dev": 4, "probe": 6, "test": 6, "external": 10}
ORDERS = ((0, 3, 6, 1, 4, 7, 2, 5, 8), (8, 5, 2, 7, 4, 1, 6, 3, 0))


def cases(k, a, b, style):
    if k == 0:
        ops = [
            ("Book", "Cancel"),
            ("Schedule", "Drop"),
            ("Reserve", "Cancel"),
            ("Book", "Call off"),
        ][style]
        return [
            (f"{op} pickup for {a}.", v + " " + a)
            for op, v in zip(ops, ("book", "drop"))
        ]
    if k == 1:
        labels = (
            "Transfer to",
            "Move to",
            "Reschedule for",
            "The corrected recipient is",
        )
        return [
            (f"Clients {a} and {b}. {labels[style]} {x}.", "move " + x) for x in (a, b)
        ]
    if k == 2:
        label = ("Approval", "Review", "Approval status", "Final decision")[style]
        return [
            (f"Book pickup for {a} if approved. {label}: {x}.", y)
            for x, y in (("approved", "book " + a), ("pending", "wait"))
        ]
    if k in (3, 4, 5):
        field, other = (
            ("invoice", "quote"),
            ("destination", "origin"),
            ("latest", "obsolete"),
        )[k - 3]
        text = ("Find", "Read", "Extract", "Report only")[style]
        return [
            (
                f"{text} {field}. {first}: {a}. {last}: {b}.",
                f"{field} {a if first==field else b}",
            )
            for first, last in ((field, other), (other, field))
        ]
    if k == 6:
        lead = ("Implement", "Build", "Compute", "Give the program for")[style]
        return [
            (f"{lead} {x} of input {a}.", y)
            for x, y in (("twice the value", "double"), ("the square", "square"))
        ]
    if k == 7:
        lead = ("then", "followed by", "and then", "before you")[style]
        return [
            (f"For {a}, {x} {lead} {y}.", u + " " + v)
            for x, y, u, v in (
                ("increment", "double", "inc", "double"),
                ("double", "increment", "double", "inc"),
            )
        ]
    label = ("Condition", "Switch", "Flag", "Selector")[style]
    return [
        (f"Input {a}. Square if on, negate otherwise. {label}: {x}.", y)
        for x, y in (("on", "square"), ("off", "neg"))
    ]


def rows(k, role):
    n = SPLITS[role]
    block = list(SPLITS).index(role)
    rng = random.Random(731 + 19 * k + block)
    chars = list(("ABCDEF", "GHIJ", "KLMN", "OPQRST", "UVWXYZ", "ZXQTRSNLHG")[block])
    rng.shuffle(chars)
    for i in range(n):
        group = NAMES[k] + "-" + role + "-" + str(i)
        first, second = chars[i], chars[(i + 1) % n]
        style = {"probe": i % 3, "test": 2, "external": 3}.get(role, 0)
        pair = cases(k, first, second, style)
        rng.shuffle(pair)
        if role == "probe":
            pair.insert(1, ("Archive note only. " + pair[0][0], pair[0][1]))
        for j, (question, y) in enumerate(pair):
            hdr = ("Request", "Record", "Function")[k // 3]
            tag = ("Action", "Answer", "Program")[k // 3]
            num = 100 * block + 10 * k + i
            prompt = f"{hdr} {num}. {question}\n{tag}:"
            if role == "external":
                prompt = f"{hdr} #{num}. Reference {chars[(i+3)%n]}. {question}\n{tag}:"
            r = dict(skill=NAMES[k], role=role, prompt=prompt, answer=y, group=group)
            if role == "probe":
                r.update(change=("base", "same", "flip")[j], cost=1)
            yield r


def make(seed=101, reverse=False, mode="benchmark", indices=None):
    order = ORDERS[int(reverse)] if indices is None else indices
    kinds = {NAMES[k]: ("pickup" if k < 3 else "exact") for k in order}
    data = [
        dict(
            skill=None,
            role="protected",
            prompt=f"Item: 23\nCopy: 23\nItem: {x}\nCopy:",
            answer=str(x),
            group="copy-" + str(x // 2),
        )
        for x in range(40, 50)
    ]
    for k in order:
        for role in ("teach", "practice", "dev", "probe", "test"):
            data.extend(rows(k, role))
    return EvolveJob.continual(
        data,
        kinds=kinds,
        settings=dict(
            mode=mode,
            seed=seed,
            rounds=3,
            steps=14,
            tokens=7,
            lr=0.001,
            context=512,
            min_accuracy=0.75,
            min_pairs=0.5,
            review_budget=3,
            max_lost=0,
            max_harm=0,
            seconds=2700,
            max_updates=3402,
        ),
    )


if __name__ == "__main__":
    import sys

    make(mode="adaptive").save(sys.argv[1])
