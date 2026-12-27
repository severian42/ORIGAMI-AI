"""Controlled shipping study. No customer data, remote calls or model-generated truth."""

import csv, json, random
from pathlib import Path
from origami import EvidenceInquiry, EvidenceSource

LABELS = (" home", " store")
CHOICES = {
    " home": [
        "deliver to my house",
        "doorstep delivery",
        "home delivery",
        "deliver to my address",
    ],
    " store": [
        "collect at the shop",
        "counter collection",
        "store pickup",
        "hold for collection",
    ],
}
SCOPE = "dispatch/v4"
PILOT = "Marcus Charlie Blair James Paul Richard Sam Rachel Grace Rob Rita Dean Amanda Emily Kevin Henry".split()
PANELS = [
    "Louis Charles Vincent Nathan Brian Martin Ted Carl Beth Margaret Linda Anna Julia Victoria Mary Rose".split(),
    "Noah Arthur George Dylan Michael Victor Joe Oscar Helen Clara Karen Lisa Sarah Maria Nancy Jessica".split(),
    "Max Jack Leo Adam Steven Matthew Daniel Mark Jane Donna Alice Amy Laura Lucy Kate Diana".split(),
]
EXTRA = "Perry Simon Alfred Peter Robert Brent Albert Wayne".split()
TRAIN = [
    "Delivery preference (home or store) for {}:",
    "Where should the package go, store or home?\n{}:",
    "Shipping destination for {}:",
    "{} wants the package sent to the",
    "For {}, the chosen location is",
    "Which destination does {} prefer? Answer home or store:",
    "{} requested shipment to",
    "Ship to the usual address. Account: {}",
    "Shipments • {}",
    "What's the delivery route for {}?",
]
CHECK = "What destination does {} prefer? Answer home or store:"
PROTECT = [
    "The capital of France is",
    "The opposite of before is",
    "The day after Friday is",
    "Two plus two equals",
    "The largest ocean is the",
    "Ice turns into",
    "A kitten is a baby",
    "The color of grass is",
]
ANCHORS = [
    f.format(k)
    for k in "Bob Sue Andrew Chris Matt Amber Tracy Susan Will Kelly David Amanda".split()
    for f in [
        "How old is {}?",
        "{}:",
        "{} is a",
        "The address for {}:",
        "What does {} want?",
        "What time is it, {}?",
        "Location of {}",
        "My name is {}",
        "Which contact did {} select? Reply home or store:",
        "{} usually lives at the",
    ]
]


def render(name):
    return [f.format(name) for f in TRAIN]


def source_data(root, names, seed):
    """Build a historical archive and a separate event checker for this simulation."""
    root = Path(root)
    root.mkdir(exist_ok=False)
    rng = random.Random(seed)
    labels = list(LABELS) * (len(names) // 2)
    rng.shuffle(labels)
    policy = dict(zip(names, labels))
    policy.update(zip(EXTRA, list(LABELS) * 4))
    rows = [[] for _ in range(6)]

    def record(j, k, a):
        phrase = rng.choice(CHOICES[a])
        msg = (
            rng.choice(
                [
                    "My usual shipping preference is",
                    "For all parcels please use",
                    "Default shipping choice —",
                    "I requested",
                ]
            )
            + " "
            + phrase
            + "."
        )
        rows[j].append((k, msg))

    other = lambda a: LABELS[1 - LABELS.index(a)]
    for i, k in enumerate(names):
        a = policy[k]
        # Two reliable witnesses, sometimes a third. A noisy digest and two mirrors often disagree.
        for j in range(3):
            if j != i % 4:
                record(j, k, a)
        for j in (3, 4, 5):
            record(j, k, other(a) if i % 4 else a)
        rows[1].append(
            (k, "I used to prefer store pickup. Could you check my parcels?")
        )
        rows[2].append(
            (k + "son", "My usual shipping preference is " + CHOICES[other(a)][0])
        )
        rows[0].append((k, "Delivery photos are retained for two weeks."))
    for i, k in enumerate(EXTRA):
        a = policy[k]
        if i == 0:
            continue
        if i == 1:
            record(0, k, a)
        if i == 2:
            for j in (3, 4, 5):
                record(j, k, a)
        if i == 3:
            for j in (0, 1, 2):
                rows[j].append((k, "I used to request store pickup for parcels."))
        if i == 4:
            for j in (0, 1):
                record(j, k, a)
                record(j, k, other(a))
        if i == 5:
            for j in (0, 1, 2):
                record(j, k, other(a))
        if i in (6, 7):
            for j in (0, 1, 2):
                record(j, k, a)
    # Recorded historical correctness counts on 40 separate control events.
    # These are simulated channel histories; they do not certify a new corpus.
    specs = [
        ("notes.md", "desk", 37),
        ("chat.jsonl", "chat", 36),
        ("events.csv", "orders", 38),
        ("digest.txt", "digest", 25),
        ("mirror.jsonl", "digest", 25),
        ("export.csv", "digest", 25),
    ]
    sources = []
    control = {}
    for j, (file, origin, hits) in enumerate(specs):
        path = root / file
        r = rows[j]
        rng.shuffle(r)
        with path.open("w", encoding="utf8", newline="") as f:
            if path.suffix == ".csv":
                writer = csv.writer(f)
                writer.writerows([["subject", "text"]] + [list(v) for v in r])
            else:
                for k, text in r:
                    f.write(
                        (
                            json.dumps(dict(subject=k, text=text))
                            if path.suffix == ".jsonl"
                            else f"{k}: {text}"
                        )
                        + "\n"
                    )
        history = [True] * hits + [False] * (40 - hits)
        rng.shuffle(history)
        control[file] = history
        sources.append(EvidenceSource(file, path, origin, sum(history), len(history)))
    (root / "calibration.json").write_text(json.dumps(control))
    # Event rows are outcomes of past orders. They never enter the index or prompt.
    events = {}
    for k, a in policy.items():
        for j, method in enumerate(reversed(LABELS)):
            if k == EXTRA[6] and j == 1:
                continue
            actual = other(a) if k == EXTRA[7] and j == 1 else a
            events[k + str(j)] = (k, method, method == actual)

    def verify(scope, k, event, proposal):
        obs = events.get(event)
        return bool(
            scope == SCOPE and obs and obs[0] == k and (obs[1] == proposal) == obs[2]
        )

    return sources, verify, policy


def inquiry(sources):
    return EvidenceInquiry(
        sources,
        scope=SCOPE,
        topic=["shipping", "parcels", "delivery", "requested"],
        choices=CHOICES,
    )


def checks_for(names, policy):
    return {CHECK.format(k): policy[k] for k in names}
