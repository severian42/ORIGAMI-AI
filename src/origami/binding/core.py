"""Two-option binding probes. Do not use keys, fitted parameters or neighboring rows."""

from collections import Counter
import re, math
from ..integrated.chat import chat
from ..completion.paths import features, retrieve
from ..completion.bindings import fragments
from ..studio.data import request

MODES = ("vote", "pointer", "exchange", "bridge")


def literal(x):
    return re.compile(r"(?<!\w)" + re.escape(x) + r"(?!\w)", re.I)


def swapper(a, b):
    pattern = re.compile(
        r"(?<!\w)(?:" + re.escape(a) + "|" + re.escape(b) + r")(?!\w)", re.I
    )
    return lambda t: pattern.sub(
        lambda m: b if m[0].casefold() == a.casefold() else a, t
    )


def link(q, docs, opts):
    endpoints = []
    for c in opts:
        hits = [i for i, d in enumerate(docs) if literal(c).search(d)]
        if len(hits) != 1:
            return None
        endpoints.append(hits[0])
    if len(set(endpoints)) != 2:
        return None
    context = [x for i, x in enumerate(docs) if i not in endpoints]

    def terms(d):
        return {m.casefold(): m for m in re.findall(r"[\w'-]+", d) if len(m) > 1}

    anchors = []
    for i in range(2):
        t = terms(docs[endpoints[i]])
        other = terms(docs[endpoints[1 - i]])
        candidates = set(t) - set(other) - set(terms(opts[i]))
        candidates = {
            x
            for x in candidates
            if x in features(docs[endpoints[i]])[1]
            and any(literal(x).search(d) for d in context)
        }
        if not candidates:
            return None

        def score(x):
            return (
                int(t[x][0].isupper() or x.isdigit()),
                -sum(bool(literal(x).search(d)) for d in context),
                len(x),
                x,
            )

        anchors.append(t[max(candidates, key=score)])
    if len(set(x.casefold() for x in anchors)) != 2:
        return None
    if any(literal(x).search(q) for x in list(anchors) + list(opts)):
        return None
    return dict(endpoints=endpoints, anchors=anchors)


def graph(q, docs, opts, method):
    # All records remain available. The graph is used for a secondary vote only.
    words = []
    origin = []
    for i, d in enumerate(docs):
        for v in fragments(d):
            words.append(v)
            origin.append(i)
    ids, trace = retrieve(q, words, method, 3)
    path = [origin[i] for i in trace.get("path", ids)]
    values = [any(literal(c).search(docs[j]) for j in path) for c in opts]
    return int(values[0]) - int(values[1])


def views(kind, question, documents, choices, mode):
    data = request(question, choices, documents)
    q, docs, opts = data["prompt"], data["documents"], data["choices"]
    if len(opts) != 2 or mode not in MODES:
        raise ValueError("Use two distinct choices and a supported probe")
    if not all(any(literal(c).search(d) for d in docs) for c in opts):
        raise ValueError("Both choices must occur in the evidence")
    a = link(q, docs, opts)
    if mode in ("bridge", "pointer") and a is None:
        mode = "vote"
    if mode == "exchange" and (
        any(literal(c).search(q) for c in opts)
        or any(literal(x).search(y) for x, y in (opts, opts[::-1]))
    ):
        mode = "vote"
    rows = []
    for reverse, negative in [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]:
        records = list(docs)
        sign = 1
        if negative and mode in ("exchange", "bridge"):
            if mode == "bridge":
                swap = swapper(*a["anchors"])
                records = [
                    d if j in a["endpoints"] else swap(d) for j, d in enumerate(records)
                ]
            else:
                records = list(map(swapper(*opts), records))
            sign = -1
        if not all(any(literal(c).search(d) for d in records) for c in opts):
            raise ValueError("Candidate lost")
        if reverse:
            records.reverse()
        labels = opts
        directive = "Read the records carefully. Follow the connections to answer the question. Reply only with the correct letter."
        if mode in ("pointer", "bridge"):
            labels = a["anchors"]
            directive = "Follow the connections in the records. Which entity supplies the answer to the question? Select that entity, not its value. Reply with the letter."
        flip = negative if mode in ("vote", "pointer") else reverse
        if flip:
            labels = labels[::-1]
            sign = -sign
        text = (
            directive
            + "\n"
            + "\n".join("- " + x for x in records)
            + "\n"
            + q
            + "\nA. "
            + labels[0]
            + "\nB. "
            + labels[1]
        )
        rows.append((chat(kind, text) + "Answer:", sign))
    return rows, a, mode
