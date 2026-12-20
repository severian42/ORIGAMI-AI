"""Source offsets and auditable features for all contiguous candidate spans."""

import re, string
import numpy as np
from .memory import keys
from ..integrated.memory import STOP

WORD = re.compile(r"[$£€]?\w+(?:[.'’‐–-]\w+)*%?")


def norm(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def clean(t):
    x = t.strip().strip('"').strip()
    return (
        ""
        if x.upper().rstrip(".!") in ("UNKNOWN", "N/A", "NOT GIVEN", "UNANSWERABLE")
        else x
    )


def features(p, q, o, *, shift=False):
    """The final row is abstention. All other answers point into the original text."""
    words = list(WORD.finditer(p))
    if not words:
        raise ValueError("No extractable words")
    n = len(words)
    a, b = np.array([(m.start(), m.end()) for m in words]).T
    bounds = np.asarray(o["bounds"])
    st = np.searchsorted(bounds[:, 1], a, side="right")
    en = np.searchsorted(bounds[:, 0], b, side="left")
    starts = np.repeat(np.arange(n), 16)
    ends = starts + np.tile(np.arange(16), n)
    valid = ends < n
    starts = starts[valid]
    ends = ends[valid]
    si, ei = st[starts], en[ends]
    valid = (ei > si) & (ei - si <= 32)
    if not np.any(valid):
        raise ValueError("No supported token spans")
    i, j, s, e = (t[valid] for t in (starts, ends, si, ei))
    loc = np.stack([a[i], b[j]], axis=1)
    length = e - s
    size = j - i + 1
    # Same candidate set and word/phrase controls in every arm.
    names = []
    columns = []

    def add(name, value, null=0.0):
        names.append(name)
        columns.append(np.append(np.broadcast_to(value, i.shape), float(null)))

    def prefix(x):
        y = np.append(0.0, np.cumsum(x, dtype=float))
        return y[j + 1] - y[i]

    def at(x, idx, default=0.0):
        return np.where(
            (idx >= 0) & (idx < len(x)), x[idx.clip(0, len(x) - 1)], default
        )

    w = [t[0] for t in words]
    query = keys(q)
    match = np.array([bool(keys(t) & query) for t in w])
    stop = np.array([t.lower() in STOP for t in w])
    cap = np.array([t[0].isupper() for t in w])
    number = np.array([bool(re.search(r"\d", t)) for t in w])
    left = np.array(
        [
            not k or bool(re.search(r"[,;:()!?\n.]", p[b[k - 1] : a[k]]))
            for k in range(n)
        ]
    )
    right = np.append(left[1:], True)
    breaks = np.array(
        [bool(re.search(r"[.!?]\s", p[b[k] : a[k + 1]])) for k in range(n - 1)]
        + [False]
    )
    add("text.null", 0, 1)
    add("text.words", np.log(size))
    add("text.single", size == 1)
    add("text.chars", np.log(1 + loc[:, 1] - loc[:, 0]))
    add("text.position", i / n)
    add("text.cross", np.minimum(prefix(breaks) - breaks[j], 1))
    add("text.punct", left[i] * 1.0 + right[j])
    add("text.stop", stop[i] * 1.0 + stop[j])
    add("text.cap", prefix(cap) / size)
    add(
        "text.name",
        cap[i] & cap[j] & ~at(cap, i - 1).astype(bool) & ~at(cap, j + 1).astype(bool),
    )
    add("text.number", prefix(number) > 0)
    add(
        "text.quantity",
        (prefix(number) > 0)
        * bool(re.search("when|year|how many|how much|number|date", q.lower())),
    )
    add("text.person", cap[i] * bool(re.match("who|where", q.lower())))
    add("text.question", prefix(match) / size)
    scan = np.append(0, np.cumsum(match))
    for k in (3, 12):
        add(
            "text.near" + str(k),
            (
                scan[np.minimum(n, j + k + 1)]
                - scan[np.maximum(i - k, 0)]
                - prefix(match)
            )
            / max(1, len(query)),
        )
    answer = clean(o["answer"])
    draft = norm(answer)
    pred = draft.split()
    # Greedy copy baseline, plus boundary and alternative first-token evidence.
    token = np.asarray(o["source"])
    generated = np.asarray(o["generated"])
    scores = np.asarray(o["scores"])
    add("native.unknown", 0, not answer)
    add("native.peak", 0, o["peaks"][0])
    add("native.score", np.maximum(-16, scores[0, s]))
    add("native.leading", token[s] == generated[0])
    add("native.start", np.array([bool(pred) and norm(t) == pred[0] for t in w])[i])
    vocab = set(pred)
    add("native.cover", prefix([norm(t) in vocab for t in w]) / size)
    add("native.length", np.minimum(np.abs(size - len(pred)), 8))
    add("native.count", np.abs(np.log((size + 1) / (len(pred) + 1))))
    exact = (
        np.array([norm(p[l:r]) == draft for l, r in loc])
        if draft
        else np.zeros(len(s), bool)
    )
    add("native.exact", exact)
    add("native.available", 0, bool(exact.any()))
    steps = np.arange(len(scores))
    idx = np.minimum(s[:, None] + steps, len(token) - 1)
    mask = steps < length[:, None]
    equal = (token[idx] == generated) & mask
    run = np.cumprod(equal, axis=1).sum(1)
    add("native.copy", run / length)
    add("native.run", np.minimum(run, 6))
    add("native.stop", (run == length) & (run == len(generated) - 1))
    add("native.coverage", equal.sum(1) / length)

    def path(matrix):
        return ((matrix[steps, idx]) * mask).sum(1) / mask.sum(1)

    add("native.path", path(np.maximum(scores, -14)))
    trace = np.asarray(o["trace"])
    aff = np.asarray(o["affinity"])
    if shift:
        trace = np.roll(trace, len(token) // 2, axis=-1)
        aff = np.roll(aff, len(token) // 2, axis=-1)
    for k, name in enumerate(
        ("cos.base", "rel.center", "rel.move", "rel.compete", "rel.dispersion")
    ):
        z = trace[k]
        if k != 2:
            add(name + ".first", z[0, s])
        add(name + ".path", path(z))
    for k, name in enumerate(("cos.question", "rel.question", "rel.surround")):
        z = aff[k]
        # Relevance of the candidate and its immediate context.
        peaks = z.max(0)
        integral = np.append(0.0, np.cumsum(peaks, dtype=float))
        add(name + ".inside", (integral[e] - integral[s]) / length)
        low = np.maximum(s - 10, 0)
        high = np.minimum(len(token), e + 10)
        add(
            name + ".near",
            (integral[high] - integral[low] - integral[e] + integral[s])
            / np.maximum(1, high - low - length),
        )
        # Mean over query words of the best matching token in this neighborhood.
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(z, ((0, 0), (8, 8)), constant_values=-np.inf), 17, axis=1
        )
        best = windows.max(2)
        add(name + ".maxsim", np.maximum(best[:, s], best[:, e - 1]).mean(0))
    matrix = np.stack(columns, axis=1)
    if not np.isfinite(matrix).all():
        raise ArithmeticError("Nonfinite feature")
    return loc, names, matrix
