"""A second panel. Both terminal sentences contain both values, both questions use identical evidence."""

import json, sys, random, time
from dataclasses import asdict
import origami
from origami.portable.receiver import changed_words, design
from origami.portable.memory import search, add
import numpy as np

ROLES = [
    (
        "The Indigo lab hired Helen.",
        "The Violet lab hired Ryan.",
        "uses {a} at home and {b} at work.",
        "What does the employee hired by the Indigo lab use at {}?",
        ("home", "work"),
        ("Linux", "Windows"),
    ),
    (
        "The Marble agency represents Grace.",
        "The Stone agency represents Pedro.",
        "was born in {a} and now lives in {b}.",
        "Where {} the client represented by the Stone agency{}?",
        ("was| born", "does| live now"),
        ("Boston", "Berlin"),
    ),
    (
        "The Flint museum invited Emily.",
        "The Ash museum invited Paul.",
        "studies {a} but teaches {b}.",
        "Which subject does the guest invited by the Flint museum {}?",
        ("study", "teach"),
        ("math", "music"),
    ),
    (
        "The Iris team recruited Kevin.",
        "The Daisy team recruited Lisa.",
        "wears {a} during practice and {b} during games.",
        "Which color does the player recruited by the Daisy team wear during {}?",
        ("practice", "games"),
        ("white", "blue"),
    ),
    (
        "The Summit hotel hosts Nina.",
        "The Grove hotel hosts Max.",
        "eats {a} in the morning and {b} in the evening.",
        "What does the guest the Summit hotel hosts eat in the {}?",
        ("morning", "evening"),
        ("fish", "fruit"),
    ),
    (
        "The Rocket band includes Anna.",
        "The Orbit band includes Leo.",
        "plays {a} on stage and {b} in private.",
        "What does the member the Orbit band includes play {}?",
        ("on stage", "in private"),
        ("drums", "piano"),
    ),
    (
        "The Maple clinic employs David.",
        "The Birch clinic employs Vera.",
        "speaks {a} with patients and {b} with staff.",
        "What language does the employee of the Maple clinic speak with {}?",
        ("patients", "staff"),
        ("Spanish", "German"),
    ),
    (
        "The Eclipse school hired Laura.",
        "The Lunar school hired Peter.",
        "reads {a} and writes {b}.",
        "What does the teacher hired by the Lunar school {}?",
        ("read", "write"),
        ("poetry", "fiction"),
    ),
]


def cases():
    rng = random.Random(291)
    for i, (a, b, pattern, q, roles, values) in enumerate(ROLES):
        names = [t.split()[-1][:-1] for t in (a, b)]
        anchor = int(a.split()[1] not in q)
        order = rng.sample(range(4), 4)
        for swap in (0, 1):
            notes = [
                t.rsplit(" ", 1)[0] + " " + names[j ^ swap] + "."
                for j, t in enumerate((a, b))
            ]
            notes += [
                name + " " + pattern.format(a=values[j], b=values[1 - j])
                for j, name in enumerate(names)
            ]
            for role, part in enumerate(roles):
                yield i, swap, role, [notes[j] for j in order], q.format(
                    *part.split("|")
                ), values[anchor ^ swap ^ role], {
                    order.index(anchor),
                    order.index(2 + (anchor ^ swap)),
                }


def inspect_frame(notes, q):
    rows = []
    x = np.ones((3, 2, 8))
    for i, n in enumerate(notes):
        rows.append(add(rows, n, x, i))
    selected, links, bad = search(rows, q, x, 2, False)
    f = design(rows, selected, q) if links and not bad else None
    return {r.id for r in selected}, changed_words(f) if f else ()


def run(model):
    rng = random.Random(770)
    start = time.perf_counter()
    with origami.autonomous(model) as bot:
        print(
            json.dumps(
                dict(
                    model=model, load=time.perf_counter() - start, info=bot.session.info
                )
            ),
            flush=True,
        )
        for i, s, r, notes, q, _, _ in cases():
            bot.clear()
            before = bot.session.work
            start = time.perf_counter()
            for note in notes:
                bot.remember(note)
            ingest = {k: v - before[k] for k, v in bot.session.work.items()}
            ingest["seconds"] = time.perf_counter() - start
            ids = [o.id for o in bot._rows]
            jobs = ["short", "preserve", "pool", "adaptive", "contrast", "reverse"]
            rng.shuffle(jobs)
            for p in jobs:
                a = bot.answer(q, policy=p, extract="changes")
                print(
                    json.dumps(
                        dict(
                            case=i,
                            swap=s,
                            role=r,
                            policy=p,
                            ingest=ingest,
                            selected=[ids.index(j) for j in a.evidence],
                            **asdict(a),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(sys.argv[1])
