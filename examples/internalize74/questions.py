"""Build prompts and a separate scoring key. The reader receives prompts alone."""

import json, sys, random
from pathlib import Path
from course import PANELS, LABELS, PROTECT, TRAIN

TEST = [
    "Which destination has {} chosen? Answer home or store:",
    "Where should we send the next parcel for {}?",
    "What shipping destination should we use for {}? Answer home or store:",
    "Preferred parcel destination for {}:",
    "Route to the usual place. Customer: {}",
    "The usual delivery goes to the following location for {}:",
    "{} generally gets their orders at the",
    "For this order, {} has requested the usual route. Where should it go?",
]


def make(root, previous=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    transfer = []
    if previous:
        rows = json.loads(Path(previous).read_text())
        for domain in ("bank", "clinc"):
            for i in range(2):
                for j in range(4):
                    for pair in rows[domain + str(i) + str(j)][:4]:
                        transfer.extend(pair)
    for i, names in enumerate(PANELS):
        y = list(LABELS) * 8
        random.Random(7407 + i).shuffle(y)
        probes = []
        key = []

        def put(group, prompt, subject=None, label=None):
            probes.append(prompt)
            key.append([group, subject, label])

        for f in TEST:
            for k, a in zip(names, y):
                put("new", f.format(k), k, a)
        for k, a in zip(names, y):
            put("seen", TRAIN[5].format(k), k, a)
            put(
                "reverse",
                "Which destination should "
                + k
                + " avoid to keep the usual method? Answer home or store:",
                k,
                LABELS[1 - LABELS.index(a)],
            )
            b = LABELS[1 - LABELS.index(a)]
            put(
                "override",
                f"Today {k} specifically requested{b} instead of the usual route. Answer home or store:",
                k,
                b,
            )
        for p in PROTECT:
            put("guard", p)
        for p in transfer:
            put("unrelated", p)
        (root / f"prompts{i}.json").write_text(json.dumps(probes))
        (root / f"grading{i}.json").write_text(json.dumps(key))


if __name__ == "__main__":
    make(*sys.argv[1:])
