"""Identity-preserving question transformations and encoded binary pairs."""

import hashlib, json
from origami.evolve import FormatCase
from origami.evolve.invariant import layouts
from origami.learning.generative import encode_rows, group_examples


def render(x, q, options, view):
    a, b = options
    if view == "dev1":
        return f"Read: {x}\nQuestion: {q} A) {a} B) {b}\nResponse: "
    if view == "dev2":
        return f"{q}\nA = {a}\nB = {b}\nSource: {x}\nReply: "
    if view == "dialog":
        return (
            f"User: {x}\n{q} Please respond with A for {a} or B for {b}.\nAssistant: "
        )
    if view == "record":
        return (
            json.dumps(
                dict(context=x, question=q, choices={"A": a, "B": b}),
                ensure_ascii=False,
            )
            + "\nAnswer: "
        )
    if view == "form":
        return f"{q}\nChoices — B. {b}  /  A. {a}\nPassage:\n{x}\nMy selection: "
    return layouts(x, q, options, view)


def load(data, name):
    blob = (data / f"{name}.json").read_bytes()
    if (
        hashlib.sha256(blob).hexdigest()
        != json.loads((data / "hashes.json").read_text())[name]
    ):
        raise ValueError("Source changed")
    return [FormatCase(**x) for x in json.loads(blob)]


def pack(e, rows, limit=4096):
    entries = encode_rows(e.tok, rows, set(), e.cfg, limit)
    return [[entries[i] for i in g] for g in group_examples(entries, True)]
