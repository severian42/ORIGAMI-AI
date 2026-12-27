"""Installed, synthetic example. No customer's data or saved results."""

from ..job import EvolveJob
from .mastery import RelationalMasteryGate


def workshop():
    """Two instructions for a print shop. The latest signed ticket has authority."""
    skills = []
    fields = {
        "print": (
            ("yes", "no"),
            ("approved", "cancelled"),
            ("start the presses", "do not print"),
        ),
        "courier": (
            ("dispatch", "collect"),
            ("delivery", "pickup"),
            ("send by post", "buyer will fetch"),
        ),
    }

    def lesson(name, part, number):
        words, other, _ = fields[name]
        ticket = f"{part}-{number}"

        def pair(template, vocab=words):
            return [
                f"Ticket {ticket}. {name} order. "
                + template.format(a=a, b=vocab[1 - i])
                + "\nEnabled:"
                for i, a in enumerate(vocab)
            ]

        return RelationalMasteryGate.family(
            f"{name}-{ticket}",
            answers=("yes", "no"),
            anchor=pair("Signed: {a}."),
            wording=pair("The client says {a}.", other),
            irrelevant=pair("Stock: satin. Signed: {a}."),
            obsolete=pair("Draft: {a}. Signed: {a}."),
            select_left=pair("Signed: {a}. Draft: {b}."),
            select_right=pair("Draft: {a}. Signed: {b}."),
        )

    for name in fields:
        parts = {
            role: sum((lesson(name, alias, i) for i in range(n)), [])
            for role, alias, n in (
                ("teach", "Birch", 4),
                ("practice", "Pine", 2),
                ("dev", "Elm", 3),
                ("test", "Maple", 2),
            )
        }
        skills.append(
            dict(
                name=name,
                depends=[] if not skills else ["print"],
                verifier="exact",
                probe=[],
                **parts,
            )
        )
    protected = [
        dict(
            group="copy", prompt=f"Item: 23\nCopy: 23\nItem: {i}\nCopy:", answer=str(i)
        )
        for i in (40, 41)
    ]
    course = EvolveJob(
        dict(
            schema="origami.job/2",
            settings=dict(
                mode="adaptive",
                review_budget=0,
                context=384,
                tokens=5,
                steps=40,
                rounds=4,
                seed=41,
                lr=0.0012,
                max_harm=0,
                max_lost=0,
            ),
            protected=protected,
            skills=skills,
        )
    )
    tasks = []
    # A simple incumbent understands familiar verbs only. Freeze it before learning.
    for split in ("format", "vocabulary", "joint", "unknown"):
        for i in range(4):
            case = f"proof-{len(tasks)+1}"
            inputs = {}
            for j, (name, (words, aliases, novel)) in enumerate(fields.items()):
                bit = (i >> j) & 1
                word = (novel if split in ("vocabulary", "joint") else words)[bit]
                if split == "unknown" and j == i % 2:
                    word = "decision pending"
                if split in ("format", "joint"):
                    text = f"{case} / {name}. Ignore the draft. Customer signed off today on '{word}' today.\nEnabled:"
                else:
                    text = f"Ticket Cypress-{i if split=='vocabulary' else i+4}. {name} order. Signed: {word}.\nEnabled:"
                # Baseline sees the same prompt as the model, never the answer key.
                tokens = set(
                    text.casefold().replace(".", " ").replace("'", " ").split()
                )
                baseline = next(
                    (
                        y
                        for k, y in enumerate(("yes", "no"))
                        if tokens.intersection((words[k], aliases[k]))
                    ),
                    None,
                )
                inputs[name] = dict(
                    prompt=text,
                    expected=None if word == "decision pending" else ("yes", "no")[bit],
                    baseline=baseline,
                )
            tasks.append(dict(id=case, split=split, fields=inputs))
    return course, dict(schema="origami.panel/1", cases=tasks)
