"""Deterministic two-role transfer events. Each layout tests the entire truth table."""

from itertools import combinations
import random

# Left and right listings describe the same event in opposite mention order.
LAYOUTS = {
    "teach": [
        (
            "{a} sent the {item} to {b}.",
            "{b} received the {item} from {a}.",
            "Who sent it?",
            "Who received it?",
        ),
        (
            "Sender {a}. Receiver {b}. Item: {item}.",
            "Receiver {b}. Sender {a}. Item: {item}.",
            "Identify the sender.",
            "Identify the receiver.",
        ),
        (
            "The {item} went from {a} to {b}.",
            "The {item} was delivered to {b} by {a}.",
            "Who shipped the item?",
            "Who took delivery?",
        ),
        (
            "{a} gave {b} a {item}.",
            "{b} got a {item} from {a}.",
            "Who gave the item?",
            "Who got the item?",
        ),
        (
            "From: {a}. To: {b}. Contents: {item}.",
            "To: {b}. From: {a}. Contents: {item}.",
            "Which code belongs to the sender?",
            "Which code belongs to the recipient?",
        ),
    ],
    "dev": [
        (
            "A {item} left {a} for {b}.",
            "A {item} reached {b} from {a}.",
            "Who dispatched it?",
            "Who was the recipient?",
        ),
        (
            "From {a}, a {item} for {b}.",
            "For {b}, a {item} from {a}.",
            "Who sent the delivery?",
            "Who received the delivery?",
        ),
        (
            "{a} shipped a {item} to {b}.",
            "{b} took delivery of a {item} sent by {a}.",
            "Where did it come from?",
            "Where did it go?",
        ),
    ],
    "test": [
        (
            "{a} mailed a {item} addressed to {b}.",
            "It was {b} who was mailed a {item} by {a}.",
            "Who put it in the mail?",
            "Who was it addressed to?",
        ),
        (
            "The person sending the {item} was {a}. It arrived at {b}.",
            "The {item} arrived at {b}. The person sending it was {a}.",
            "Give the originating party.",
            "Give the receiving party.",
        ),
        (
            "{a} handed over the {item} and {b} accepted it.",
            "{b} accepted the {item} that {a} handed over.",
            "Which person relinquished the item?",
            "Which person accepted the item?",
        ),
        (
            "A {item} was forwarded by {a} into the care of {b}.",
            "Into the care of {b} went a {item} forwarded by {a}.",
            "Whose hands did it leave?",
            "Whose hands did it end up in?",
        ),
        (
            "{a} was the donor of a {item} and {b} the beneficiary.",
            "{b} was the beneficiary of a {item} and {a} the donor.",
            "Name the giver.",
            "Name the beneficiary.",
        ),
        (
            "The {item} originated with {a} before reaching {b}.",
            "The {item} reached {b} after leaving {a}.",
            "Which person was the source?",
            "Which person was the destination?",
        ),
        (
            "A {item} changed hands. {a} passed it on to {b}.",
            "A {item} changed hands. {b} took it from {a}.",
            "Who passed it on?",
            "Who took it?",
        ),
        (
            "A {item} departed from {a} and was collected by {b}.",
            "A {item} was collected by {b} after departure from {a}.",
            "Who was responsible for dispatch?",
            "Who picked it up?",
        ),
    ],
}
ITEMS = dict(
    teach="book parcel letter scarf key coin bag ticket card lamp".split(),
    dev=["folder", "magazine"],
    test="package jacket device badge watch map gift voucher".split(),
)


def events(split, count, seed=817):
    rng = random.Random(seed)
    letters = {"teach": "ABCDEFGHIJKL", "dev": "MNOPQR", "test": "STUVWXYZ"}[split]
    pairs = list(combinations(letters, 2))
    rng.shuffle(pairs)
    styles = LAYOUTS[split]
    out = []
    for k in range(count):
        a, b = pairs[k % len(pairs)]
        if rng.randrange(2):
            a, b = b, a
        style = (k + k // len(pairs)) % len(styles)
        if split == "test":
            style = (k % len(pairs) + 3 * (k // len(pairs))) % len(styles)
        one, two, q1, q2 = styles[style]
        item = rng.choice(ITEMS[split])
        rows = []
        for layout in (one, two):
            for x, y in ((a, b), (b, a)):
                fact = layout.format(a=x, b=y, item=item)
                for query, target in ((q1, x), (q2, y)):
                    rows.append(
                        dict(
                            prompt=f"{fact}\n{query} Answer with the letter only.\nAnswer:",
                            answer=target,
                        )
                    )
        out.append(dict(key=f"{split}/{k}", style=style, rows=rows))
    return out
