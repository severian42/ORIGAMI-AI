"""Conversation-local evidence with inferred links and explicit revision provenance."""

from dataclasses import dataclass, field
from collections import Counter
import math, re
import numpy as np
from ..free.context import terms, PAST
from .direction import unit

MARK = re.compile(
    r"^(?:(?:correction|update|actually|revised|instead|to clarify|sorry)\s*[:,!–—-]?\s+)",
    re.I,
)
NOISE = set(
    "now previous current previously new today before original latest currently still please tell give me my remember what which where when whose show only answer just who why earlier".split()
)


def keys(text):
    return terms(text) - NOISE


def split(text):
    return [
        s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()
    ]


def slot(text):
    # A candidate slot needs a stable subject and relation. Never infer an
    # overwrite from embedding proximity. Reject negations and coordinated values.
    m = re.fullmatch(
        r"(.+?\s+(?:is|are|was|uses|lives in|works at|belongs to|reports to|sits in|equals|has|will be)|.+?\s*[:=])\s*(.+?)\s*[.!]?",
        text,
        re.I,
    )
    if (
        not m
        or not keys(m[1])
        or re.search(r"\b(?:never|not|no|and|or|might|may|if)\b", text, re.I)
    ):
        return None
    return (" ".join(m[1].lower().split()), m[2].strip())


@dataclass(frozen=True, eq=False)
class Record:
    id: int
    text: str
    state: np.ndarray = field(repr=False)
    words: frozenset
    binding: tuple | None
    replaces: tuple = ()

    @property
    def pooled(self):
        return self.state[:, 1]


def active(rows):
    removed = {k for r in rows for k in r.replaces}
    return [r for r in rows if r.id not in removed]


def align(live, content, state):
    # Local parallel wording without a predefined attribute name. Accept only a
    # uniquely anchored, unnegated near-copy with an unchanged first content word.
    from ..integrated.memory import words

    names = words(content)
    if len(names) < 3 or re.search(
        r"\b(?:never|not|if|might|may|maybe)\b", content, re.I
    ):
        return ()
    choices = []
    for r in live:
        original = words(r.text)
        if not original or names[0] != original[0]:
            continue
        overlap = len(keys(content) & r.words)
        union = len(keys(content) | r.words)
        if overlap < 2 or overlap < union * 0.5:
            continue
        agreement = float((unit(state[:, 1]) * r.pooled).sum(-1).mean())
        if agreement < 0.5:
            continue
        choices.append((overlap / union + 0.3 * agreement, r.id))
    choices.sort(reverse=True)
    if not choices or len(choices) > 1 and choices[0][0] - choices[1][0] < 0.1:
        return ()
    return (choices[0][1],)


def add(rows, text, state, index, replace=None):
    explicit = bool(MARK.match(text))
    content = MARK.sub("", text, count=1).strip()
    if not content:
        raise ValueError("Empty correction")
    binding = slot(content)
    live = active(rows)
    if replace is not None:
        if type(replace) != int or replace not in {r.id for r in live}:
            raise ValueError("Correction must point to a live observation")
        superseded = (replace,)
    elif explicit and binding:
        superseded = tuple(
            r.id for r in live if r.binding and r.binding[0] == binding[0]
        )
    elif explicit:
        superseded = align(live, content, state)
    else:
        superseded = ()
    if not superseded and any(r.text == content for r in live):
        return None
    return Record(
        index, content, unit(state), frozenset(keys(content)), binding, superseded
    )


def conflicts(rows):
    by = {}
    for r in rows:
        if r.binding:
            by.setdefault(r.binding[0], set()).add(r.binding[1].casefold())
    return {k for k, v in by.items() if len(v) > 1}


def search(rows, q, probe, k, geometry):
    """Discover query links, then complementary two-hop paths on this request."""
    past = bool(PAST.search(q))
    live = active(rows)
    if past:
        initial = bool(
            re.search(r"\b(initial|first|original|originally|earliest)\b", q, re.I)
        )
        previous = {i for r in live for i in r.replaces}
        live = [
            r
            for r in rows
            if (
                not r.replaces
                if initial
                else r.id in previous or r in live and not r.replaces
            )
        ]
    if not live:
        return [], [], False
    query = keys(q)
    freq = Counter(t for r in live for t in r.words)

    def mass(ts):
        return sum(math.log1p((1 + len(live)) / freq[t]) for t in sorted(ts))

    pooled = np.stack([r.pooled for r in live])
    # Subtract the shared background before scoring native alignment.
    mu = pooled.mean(0)
    centered = unit(pooled - mu)
    cos = (centered * unit(unit(probe[:, 1]) - mu)).sum(-1).mean(-1)
    coverage = [query & r.words for r in live]
    score = [
        mass(c) / math.sqrt(1 + 0.08 * len(r.words)) for c, r in zip(coverage, live)
    ]

    def value(i):
        return score[i] + (0.48 * float(cos[i]) if geometry else 0.0)

    order = sorted(range(len(live)), key=lambda i: (value(i), live[i].id), reverse=True)
    direct = [i for i in order if coverage[i]]
    if not direct:
        if (
            geometry
            and len(live) >= 3
            and cos[order[0]] > 0.55
            and cos[order[0]] - cos[order[1]] > 0.18
        ):
            return [live[order[0]]], [], False
        return [], [], False
    chosen = [direct[0]]
    links = []
    # A bridge must connect via a non-query term. Prefer paths that explain
    # additional query terms, and avoid edges made of common background words.
    while len(chosen) < k:
        have = set.union(*(set(coverage[i]) for i in chosen))
        options = []
        for i in order:
            if i in chosen:
                continue
            for j in chosen:
                join = {
                    t
                    for t in (live[i].words & live[j].words) - query
                    if freq[t] <= max(2, len(live) // 2)
                }
                extra = coverage[i] - have
                if not (join or extra):
                    continue
                native = (
                    float((centered[i] * centered[j]).sum(-1).mean())
                    if geometry
                    else 0.0
                )
                gain = mass(extra) + 0.8 * mass(join) + 0.25 * value(i) + 0.25 * native
                options.append((gain, live[i].id, i, j, bool(join)))
        if not options:
            break
        _, _, i, j, linked = max(options)
        chosen.append(i)
        if linked:
            links.append((live[j].id, live[i].id))
    selected = [live[i] for i in chosen]
    bad = conflicts(live)
    ambiguous = any(r.binding and r.binding[0] in bad for r in selected)
    return sorted(selected, key=lambda r: r.id), links, ambiguous


REQUEST = re.compile(
    r"^(?:write|give|explain|summari[sz]e|help|tell|create|please|translate|show|find|answer|return|ignore|make|use|can|describe|generate|what|which|when|how|where|who|why|whose|does|do|could|would|should|is|are)\b",
    re.I,
)


def partition(text):
    """Only ingest leading assertions. Do not treat question suffixes as user facts."""
    pieces = split(text)
    for i, p in enumerate(pieces):
        if (
            "?" in p
            or REQUEST.match(p)
            or not (
                p.endswith(".")
                or MARK.match(p)
                or slot(p)
                or p.lower().startswith("remember ")
            )
        ):
            return pieces[:i], text[text.index(p) :] if i else text
    return pieces, text
