"""Did the delivery follow the customer's chosen shipping service? No dataset download."""

import argparse
from itertools import product
from pathlib import Path
from origami import LatentComposer, RelationalOperator

PHRASES = {
    "requested": ("collect the parcel in store", "have the order delivered to my home"),
    "observed": ("picked up at the shop", "delivered to the house"),
    "outcome": ("fulfilled as requested", "wrong shipping method"),
}
STEMS = {
    "requested": [
        "I want to",
        "I prefer to",
        "My choice is to",
        "Can I",
        "Please let me",
        "I would like to",
        "The buyer wants to",
        "I'd prefer to",
        "We'd like to",
        "We asked to",
        "The client chose to",
        "They opted to",
    ],
    "observed": [
        "The parcel was",
        "It was",
        "The order was",
        "The package was",
        "This item was",
        "The shipment was",
        "Her parcel was",
        "Their order was",
        "The box was",
        "The item was",
        "Your package was",
        "His order was",
    ],
    "outcome": [
        "Review result",
        "Ticket classification",
        "Service check",
        "Final outcome",
        "Resolution",
        "Staff finding",
        "Category",
        "Decision",
        "Review",
        "Case assessment",
        "Delivery review",
        "Verdict",
    ],
}
LEARN = {
    "requested": (
        [
            "I'd like to collect it at the shop.",
            "Pick up in the store please.",
            "I'll come to the shop myself.",
            "Leave it in store for collection.",
        ],
        [
            "Send it to my house.",
            "Home delivery please.",
            "Deliver to my front door.",
            "I'd like it shipped to my home.",
        ],
    ),
    "observed": (
        [
            "They collected it in store.",
            "It was picked up from the shop.",
            "The buyer picked it up at the store.",
            "In-store collection completed.",
        ],
        [
            "A courier delivered to their home.",
            "The order reached the house.",
            "It was delivered to the address.",
            "The parcel was left at home.",
        ],
    ),
    "outcome": (
        [
            "Request honored.",
            "Correct method.",
            "Shipped as requested.",
            "No mismatch.",
        ],
        [
            "Request violated.",
            "Wrong method.",
            "Shipping error.",
            "Customer instructions ignored.",
        ],
    ),
}
RECORDS = {
    " Alice": "The shipping method was correct.",
    " Bob": "The shipping method was wrong.",
}
TEST = (
    ["Let me pick it up in store.", "Please deliver to my house."],
    ["The order was collected at the shop.", "The package arrived at the house."],
)


# These role descriptions are approved training data. None of TEST is included.
EXTRA = {
    "requested": (
        [
            "Hold at the store for me.",
            "I prefer pickup at your branch.",
            "Keep my parcel for shop collection.",
            "I'll pick the order up myself.",
        ],
        [
            "Bring it to my home.",
            "I need a courier to deliver to my door.",
            "Please ship my order to my address.",
            "My preference is home delivery.",
        ],
    ),
    "observed": (
        [
            "Collected by customer in the store.",
            "The shop handed it to the buyer.",
            "The customer picked it up.",
            "The delivery ended with store collection.",
        ],
        [
            "Delivered to the doorstep.",
            "The box reached the customer's home.",
            "Home delivery was completed.",
            "A driver took the package to the house.",
        ],
    ),
    "outcome": (
        [
            "The order matched the instructions.",
            "The requested option was used.",
            "No service error.",
            "The shipping method was correct.",
        ],
        [
            "The option differed from the order.",
            "The delivery was incorrect.",
            "Service mismatch.",
            "The shipping method was wrong.",
        ],
    ),
}


def texts(name, i):
    return LEARN[name][i] + EXTRA[name][i]


def teach(m, save):
    for name in PHRASES:
        rows = [
            (STEMS[name][i] + " " + phrase, STEMS[name][i + 1] + " " + phrase)
            for phrase in PHRASES[name]
            for i in range(0, 12, 2)
        ]
        # Link varied descriptions instead of learning only the shared boilerplate.
        for i in range(2):
            examples = texts(name, i)
            rows.extend(zip(examples[:4], examples[4:]))
        registry = set(rows)
        m.fit(name, rows, verify=lambda a, b: (a, b) in registry)
        m.save_skill(name, save / (name + ".safetensors"))
    # The independent fixture checks both shipping choices. Only verified text triples
    # reach the operator. No rule, fixture ID or destination name is available at inference.
    register = {
        (t, u): list(RECORDS.values())[int(i != j)]
        for i, j in product(range(2), repeat=2)
        for a, t in enumerate(texts("requested", i))
        for b, u in enumerate(texts("observed", j))
        if a != b
    }
    op = RelationalOperator(m, *PHRASES)
    op.fit(
        [(t, u, y) for (t, u), y in register.items()],
        verify=lambda t, u, y: register.get((t, u)) == y,
        rank=1,
        shrink=1.0,
        refine=3,
    )
    op.save(save / "operator.safetensors")
    return op


def exercise(op, tests):
    predictions = []
    for i, j in product(range(2), repeat=2):
        q, r = tests[0][i], tests[1][j]
        direct = op.match(q, r, RECORDS)
        native = op.compose(q, r, RECORDS)
        expected = " Alice" if i == j else " Bob"
        predictions.append((expected, direct["answer"], native["answer"]))
        print(
            q,
            r,
            "Expected",
            expected,
            "Direct",
            direct["answer"],
            "Native",
            native["answer"],
        )
    print(
        "Correct out of four", *[sum(v[0] == v[i] for v in predictions) for i in [1, 2]]
    )
    return predictions


def check(m, op):
    print("Receiver", m.calibrate()["action"])
    print("Familiar wording in withheld combinations")
    familiar = [
        [texts(name, i)[0] for i in range(2)] for name in ("requested", "observed")
    ]
    first = exercise(op, familiar)
    print("Unfamiliar wording")
    second = exercise(op, TEST)
    return first, second


def demo(model, backend, save):
    save.mkdir(exist_ok=False)
    with LatentComposer(model, backend=backend) as m:
        before = check(m, teach(m, save))
    with LatentComposer(model, backend=backend) as m:
        for name in reversed(PHRASES):
            m.load_skill(name, save / (name + ".safetensors"))
        op = RelationalOperator(m, *PHRASES)
        op.load(save / "operator.safetensors")
        if before != check(m, op):
            raise RuntimeError("Changed decisions after reload")
        print("Reopened and replayed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    p.add_argument("--save", type=Path, required=True, help="New private folder")
    demo(**vars(p.parse_args()))
