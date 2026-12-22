"""Input contract shared by local requests and the public receiver recordings."""

from ..portable.session import _finite

DECODER = dict(
    source="The cats",
    donor="The cat",
    choices=[" are", " is"],
    target=" is",
    min_gain=0.05,
    max_interference=0.1,
    strength=0.25,
    control=dict(
        pairs=[["The " + n + "s", "The " + n] for n in ("dog", "house", "book")],
        verify_on="The cars",
        protect=["The bird"],
    ),
)
CLASSIFIER = dict(
    source=["The meeting is cancelled.", "The meeting will take place."],
    donor=["The meeting is cancelled.", "The meeting is cancelled."],
    choices=None,
    target="entailment",
    min_gain=0.05,
    max_interference=0.1,
    strength=0.25,
    control=dict(
        pairs=[
            [
                ["The oven is cold.", "The oven is hot."],
                ["The oven is cold.", "The oven is cold."],
            ],
            [
                ["The desk is empty.", "The desk is full."],
                ["The desk is empty.", "The desk is empty."],
            ],
        ],
        verify_on=["The show is sold out.", "Tickets are available."],
        protect=[["The door is open.", "The door is open."]],
    ),
)


def prepare(spec, classifier):
    if type(spec) != dict or set(spec) != set(DECODER):
        raise ValueError("Incomplete receiver settings")

    def text(x):
        if type(x) != str or not x.strip() or len(x) > 512 or "<|" in x or "\0" in x:
            raise ValueError("Use plain text between 1 and 512 characters")
        return x

    def item(x):
        if classifier and isinstance(x, list) and len(x) == 2:
            return tuple(map(text, x))
        return text(x)

    target = text(spec["target"])
    choices = spec["choices"]
    if classifier:
        if choices is not None:
            raise ValueError("Classifiers use the checkpoint labels")
    elif (
        type(choices) != list
        or len(choices) != 2
        or target not in list(map(text, choices))
        or choices[0] == choices[1]
    ):
        raise ValueError("Target must match one of two distinct completions")
    for k, low, high in (
        ("strength", 1e-6, 0.8),
        ("min_gain", 1e-6, 1e6),
        ("max_interference", 0, 1e6),
    ):
        _finite(spec[k], low, high)
    kw = dict(spec, source=item(spec["source"]), donor=item(spec["donor"]))
    c = kw.pop("control")
    pairs = []
    if c is not None:
        if type(c) != dict or set(c) != {"pairs", "verify_on", "protect"}:
            raise ValueError("Control needs pairs, verify_on and protect")
        if (
            type(c["pairs"]) != list
            or not 1 <= len(c["pairs"]) <= 6
            or any(type(r) != list or len(r) != 2 for r in c["pairs"])
        ):
            raise ValueError("Use one to six pairs of inputs")
        if type(c["protect"]) != list or not 1 <= len(c["protect"]) <= 4:
            raise ValueError("Use one to four protected inputs")
        pairs = [tuple(map(item, r)) for r in c["pairs"]]
        kw.update(verify_on=item(c["verify_on"]), protect=list(map(item, c["protect"])))
    return kw, pairs


def run(model, spec, classifier):
    kw, pairs = prepare(spec, classifier)
    s = model._session if classifier else model
    before = s.work
    if pairs:
        rows = [kw["source"], kw["donor"], kw["verify_on"], *kw["protect"]] + [
            x for pair in pairs for x in pair
        ]
        if len({tuple(s._ids(x)) for x in rows}) != len(rows):
            raise ValueError(
                "Use distinct inputs for fit, donor, source, verification and protection"
            )
        kw["relation"] = s.learn(pairs)
    report = s.sensitivity(**kw).inspect()
    report["total_work"] = {k: v - before[k] for k, v in s.work.items()}
    return report
