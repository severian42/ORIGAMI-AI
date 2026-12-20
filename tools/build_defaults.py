"""Rebuild the default profile exclusively from invented, seeded examples."""

import random
import sys
from pathlib import Path
import numpy as np
import torch
from origami.compiler import Compiler
from origami.compiler.articles import article_matrix, fit_ranker

R = random.Random(465921)
names = "Kai Tessa Mia Jan Leo Nell Oscar Pavel Uma Wade Nina Zed Hugh Erin Beau Molly Greg Irma Hank Luke Jules Carl Ian Faye Dean Vera Raul Sean".split()
fresh = "Ida Juno Edgar Ravi Maya Felix Priya Yuki Marta Noor Cora Nico Eden Nia Jae Quinn Lia Soraya Devon Leon Ken Kat".split()
things = "opal lamp carnelian mallet chessboard amulet trumpet blanket radio medal pebble drum violin scarf token locket ticket whistle compass glass guitar".split()
new = "lantern vase brooch emerald painting clock wrench camera bicycle map pendant diamond wallet helmet journal tablet keyboard bag candle".split()
phrases = [
    [
        "{a} and {b} traded belongings",
        "{a} exchanged items with {b}",
        "{b} and {a} swapped their parcels",
        "{a} and {b} switch places",
    ],
    [
        "{a} copied the entry from {b}",
        "{b} shared the value with {a}",
        "{a} took the same item as {b}",
    ],
    [
        "{a} chatted with {b}",
        "{a} and {b} stayed put",
        "{b} asked {a} about the weather",
    ],
]
novel = [
    ["{b} traded with {a}", "{a} and {b} exchanged their parcels"],
    ["{a} copied what {b} held", "{b} gave a duplicate to {a}"],
    ["{b} greeted {a}", "{a} and {b} talked privately"],
]


def controlled(g, n, length, test=False, shift=False):
    labels = R.sample(new if test else things, n)
    options = labels.copy()
    R.shuffle(options)
    actors = R.sample(fresh if test else names, n)
    init = R.choice(
        [
            "{a} picked the {v}",
            "{a} has the {v}",
            "The {v} belongs to {a}",
            "{a} started with the {v}",
        ]
        if not shift
        else ["The {v} initially went to {a}", "{a} was assigned the {v}"]
    )
    q = R.choice(
        [
            "What does {a} hold now?",
            "Which item would {a} have?",
            "Tell me the final item for {a}.",
        ]
        if not shift
        else ["Give the final selection of {a}.", "What ended up with {a}?"]
    )

    def value(events, t):
        x = list(range(n))
        for op, i, j, s in events:
            if op == 0:
                x[i], x[j] = x[j], x[i]
            if op == 1:
                x[i] = x[j]
        return labels[x[t]]

    for _ in range(200):
        events = []
        for j in range(length):
            i, k = R.sample(range(n), 2)
            op = R.choice([0, 0, 0, 1, 1, 2])
            events.append((op, i, k, R.choice((novel if shift else phrases)[op])))
        t = R.randrange(n)
        alt = events[::-1]
        if value(events, t) != value(alt, t):
            break
    else:
        raise ValueError("Cannot find separating history")
    out = []
    for var, es, who in [
        ("original", events, actors),
        ("changed", alt, actors),
        ("renamed", events, R.sample(fresh if test else names, n)),
    ]:
        sentences = [init.format(a=a, v=v) for a, v in zip(who, labels)]
        if var == "renamed":
            R.shuffle(sentences)
        sentences.extend(s.format(a=who[i], b=who[j]) for op, i, j, s in es)
        text = ". ".join(sentences) + ". " + q.format(a=who[t])
        out.append(
            dict(
                text=text,
                choices=options,
                group=g,
                variant=var,
                answer=options.index(value(es, t)),
            )
        )
    return out


def articles(n):
    rows = []
    targets = []
    for i in range(n):
        labels = R.sample(names + fresh, 10)
        project = R.sample(things + new, 5)
        docs = []
        for j in range(5):
            docs.extend(
                [
                    dict(
                        title=labels[2 * j],
                        sentences=[
                            f"The {project[j]} festival was organized by {labels[2*j+1]}.",
                            f"Last year's host was {labels[(2*j+3)%10]}.",
                        ],
                    ),
                    dict(
                        title=labels[2 * j + 1],
                        sentences=[
                            f"{labels[2*j+1]} currently lives in {R.choice(fresh)}."
                        ],
                    ),
                ]
            )
        target = R.randrange(5)
        question = f"Where does the organizer of the {project[target]} festival live?"
        title = labels[target * 2 + 1]
        if i % 3 == 0:
            title = labels[target * 2]
            question = f"Who organized the {project[target]} festival?"
        R.shuffle(docs)
        rows.append(np.column_stack(article_matrix(dict(question=question, docs=docs))))
        targets.append([d["title"] == title for d in docs])
    return np.stack(rows), np.asarray(targets, dtype=int)


def main(path):
    torch.set_num_threads(1)
    rows = [
        row
        for i in range(360)
        for row in controlled("s" + str(i), R.randint(3, 5), R.randint(2, 5))
    ]
    c = Compiler.fit(rows, contrast=0.0, epochs=12)
    train, y = articles(240)
    valid, vy = articles(48)
    spec, _ = fit_ranker(train, y, valid, vy)
    c.article = dict(extended=True, spec=spec)
    c.meta = dict(profile="synthetic-v1", fit=len(rows), articles=len(train))
    c.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
