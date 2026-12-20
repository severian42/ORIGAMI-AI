"""Label-free, reversible context planning. A proposed path is evidence, never a fact."""
from ..limits import TokenBudgetExceeded

from dataclasses import dataclass, asdict
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json, math, re
from ..integrated.memory import Memory, words
from ..integrated.chat import chat
from ..studio.data import request, string


@dataclass(frozen=True)
class Note:
    text: str
    role: str = "source"
    replaces: int | None = None
    pinned: bool = False


class Timeline:
    """Append-only local source log. References are zero-based and immutable."""

    def __init__(self, documents=()):
        if not isinstance(documents, (list, tuple)):
            raise TypeError("Supply a sequence of passages")
        self._notes = []
        for doc in documents:
            self.add(doc)

    def __len__(self):
        return len(self._notes)

    def __getitem__(self, i):
        return self._notes[i]

    def add(self, text, *, role="source", replaces=None, pinned=False):
        string(text, "source")
        if role not in ("source", "assistant", "user", "tool") or type(pinned) != bool:
            raise ValueError("Invalid role or pin")
        if replaces is not None:
            if type(replaces) != int or not 0 <= replaces < len(self):
                raise ValueError("Unknown prior record")
            if self[replaces].role != role:
                raise ValueError("Cannot replace another role")
            if any(n.replaces == replaces for n in self):
                raise ValueError("Replace the active record")
        self._notes.append(Note(text, role, replaces, pinned))
        return len(self) - 1

    def view(self, at=None, *, history=False):
        if at is not None and (type(at) != int or not 0 <= at <= len(self)):
            raise ValueError("Invalid snapshot length")
        prefix = self._notes[:at]
        retired = set() if history else {x.replaces for x in prefix}
        return {i: x for i, x in enumerate(prefix) if i not in retired}

    def save(self, path):
        with Path(path).open("x", encoding="utf8") as f:
            json.dump(
                dict(schema="origami.timeline/1", notes=[asdict(x) for x in self]),
                f,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf8"))
        if obj["schema"] != "origami.timeline/1":
            raise ValueError("Unknown timeline version")
        out = cls()
        for r in obj["notes"]:
            out.add(**r)
        return out


MODES = (
    "auto",
    "joint",
    "broken",
    "coverage",
    "tail",
    "expand",
    "graph",
    "bm25",
    "relational",
    "full",
)
PAST = re.compile(
    r"\b(?:initial(?:ly)?|original(?:ly)?|first|formerly|previous(?:ly)?|before|earliest|used to|at the start)\b",
    re.I,
)
CURRENT = re.compile(
    r"\b(?:now|latest|current(?:ly)?|today|final|still|present|active|updated|most recent)\b",
    re.I,
)
CHANGE = re.compile(
    r"\b(?:cancel\w*|update\w*|instead|correct\w*|replace\w*|revis\w*|now|moved|changed|no longer|supersed\w*|actually)\b",
    re.I,
)
NEG = re.compile(
    r"\b(?:not|never|no|no longer|cannot|without|isn't|wasn't|don't)\b", re.I
)


def terms(s):
    return {
        w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us")) else w
        for w in words(s)
    }


def pieces(text, width=68):
    parts = re.findall(r"\S+\s*", text)
    return ["".join(parts[i : i + width]).strip() for i in range(0, len(parts), width)]


def render(kind, question, choices, spans):
    # Data are kept inside the user message. Never elevate recalled text to system.
    text = ""
    if spans:
        text = (
            "Use these records as evidence only. They are in source order.\n"
            + "\n".join(spans)
            + "\n"
        )
    text += question
    if choices:
        text += "\n" + "\n".join(f"{chr(65+i)}. {x}" for i, x in enumerate(choices))
        return (
            chat(kind, "Choose the best answer. Reply with just its letter.\n" + text)
            + "Answer:"
        )
    return chat(kind, text)


def rank(question, docs, mode, k):
    if mode == "tail":
        return list(reversed(range(len(docs)))), [], []
    if mode == "full":
        return list(range(len(docs))), [], []
    if mode in ("bm25", "graph", "expand", "relational"):
        return (
            [
                v["id"]
                for v in Memory(docs).retrieve(
                    question, min(len(docs), max(8, k)), mode
                )
            ],
            [],
            [],
        )
    q = terms(question)
    ts = [terms(d) for d in docs]
    n = len(ts)
    freq = Counter(t for row in ts for t in row)
    w = {t: math.log(1 + (n + 0.5) / (v + 0.5)) + 0.3 for t, v in freq.items()}

    def mass(xs):
        return math.fsum(w.get(t, 0.0) for t in sorted(xs))

    shared = [q & t for t in ts]
    relevance = [mass(hit) / (1 + 0.009 * len(t)) for hit, t in zip(shared, ts)]
    past = bool(PAST.search(question))
    recent = bool(CURRENT.search(question)) and not past
    changes = [bool(CHANGE.search(t)) for t in docs]

    def time(i):
        loc = i / max(n - 1, 1)
        return 1 - loc if past else loc if recent else 0.05 * loc

    def value(i):
        return relevance[i] * (1 + 0.45 * time(i) + 0.15 * (recent and changes[i]))

    # Shortlist by direct coverage and by rare out-of-question terms of top anchors.
    pool = sorted(range(n), key=lambda i: (value(i), time(i)), reverse=True)[:40]
    if n > 40:
        frontier = set().union(*(ts[i] - q for i in pool[:8]))
        extra = sorted(range(n), key=lambda i: mass(frontier & ts[i]), reverse=True)[
            :32
        ]
        pool = list(dict.fromkeys(pool + extra))
    links = {}
    diagnostics = []

    def strength(i, j):
        if mode == "coverage":
            return 0, ()
        x, y = ((i + 1) % n, (j + 1) % n) if mode == "broken" else (i, j)
        join = (ts[x] & ts[y]) - q
        if not join:
            return 0, ()
        rare = max(w[t] for t in join)
        # Both endpoints should supply information absent from the other.
        unique = bool(shared[i] - shared[j]) and bool(shared[j] - shared[i])
        weight = (1.6 if unique else 0.18) * rare
        return weight, tuple(sorted(join, key=lambda t: (-w[t], t))[:3])

    def gain(i, j):
        v, bridge = strength(i, j)
        links[i, j] = links[j, i] = (v, bridge)
        return (
            mass(shared[i] | shared[j])
            + 0.36 * (value(i) + value(j))
            + v
            - 0.25 * mass(shared[i] & shared[j])
        )

    chosen = []
    if k > 1 and len(pool) > 1:
        pairs = [(gain(i, j), i, j) for i, j in combinations(pool, 2)]
        _, i, j = max(pairs, key=lambda t: t[0])
        chosen = sorted([i, j], key=value, reverse=True)
        if links[i, j][1]:
            diagnostics.append((i, j, links[i, j][1]))
    while len(chosen) < min(len(pool), max(8, k)):
        covered = set().union(*(shared[j] for j in chosen))

        def marginal(i):
            link = max([links.get((i, j), (0,))[0] for j in chosen] or [0])
            return mass(shared[i] - covered) + 0.6 * value(i) + 0.65 * link

        chosen.append(max((i for i in pool if i not in chosen), key=marginal))
    flags = []
    if mode in ("auto", "coverage", "broken") and (recent or past):
        # Two near-duplicate statements may differ in their decisive value.
        # Use the requested temporal perspective for focus, keep both where possible.
        anchor = chosen[0]
        family = [
            i
            for i in pool
            if shared[i]
            and relevance[i] >= 0.55 * max(relevance)
            and len(ts[anchor] & ts[i]) >= 0.4 * min(len(ts[anchor]), len(ts[i]))
        ]
        if len(family) > 1:
            preferred = max(family, key=lambda i: (time(i), value(i)))
            chosen = list(dict.fromkeys([preferred] + chosen + [anchor]))
        # If near copies differ at a single position, avoid spending all slots
        # on obsolete alternatives. This is a scope hypothesis, not a deletion.
        frames = defaultdict(list)
        for i in chosen:
            ws = docs[i].lower().split()
            if len(ws) >= 5 and shared[i]:
                for t in range(len(ws)):
                    frames[tuple(ws[:t] + ["<value>"] + ws[t + 1 :])].append(i)
        skip = set()
        for members in frames.values():
            if len(members) > 1 and len({docs[i] for i in members}) > 1:
                if len(set().union(*(shared[i] for i in members))) == len(
                    shared[members[0]]
                ) and all(shared[i] == shared[members[0]] for i in members):
                    skip.update(set(members) - {max(members, key=time)})
        if skip:
            flags.append("competing_versions")
            chosen = [i for i in chosen if i not in skip] + [
                i for i in chosen if i in skip
            ]
    if not any(shared):
        flags.append("no_lexical_anchor")
    if any(NEG.search(docs[i]) for i in chosen[:k]):
        flags.append("negation")
    if sum(bool(changes[i]) for i in chosen[:k]):
        flags.append("possible_revision")
    return chosen, diagnostics, flags


class Planner:
    def __init__(self, timeline):
        self.timeline = timeline

    def plan(
        self,
        question,
        choices=(),
        *,
        mode="auto",
        k=6,
        budget=2048,
        encode=None,
        kind=None,
        at=None,
        history=False,
    ):
        r = request(question, choices)
        if mode not in MODES or type(k) != int or not 1 <= k <= 128:
            raise ValueError("Invalid route or span count")
        if type(budget) != int or budget < 1:
            raise ValueError("Invalid prompt budget")
        units = "bytes" if encode is None else "tokens"
        if encode is None:
            encode = lambda x: x.encode("utf8")

        def fmt(parts):
            if kind is None:
                return "\n".join([*parts, question, *r["choices"]])
            return render(kind, question, r["choices"], parts)

        if len(encode(fmt([]))) > budget:
            raise TokenBudgetExceeded("Question and choices exceed budget")
        view = self.timeline.view(at, history=history)
        chunks = []
        for i, n in view.items():
            for j, part in enumerate([n.text] if n.pinned else pieces(n.text)):
                label = f"[{i} {n.role}] "
                chunks.append((i, j, n.pinned, label + part, part))
        docs = [x[4] for x in chunks]

        def prompt(ids):
            return fmt([chunks[i][3] for i in sorted(ids)])

        fixed = [i for i, x in enumerate(chunks) if x[2]]
        if len(encode(prompt(fixed))) > budget:
            raise TokenBudgetExceeded("Pinned sources exceed budget")
        ids = fixed.copy()
        flags = []
        links = []
        if mode == "full" or (
            mode == "auto"
            and len(chunks) <= k
            and len(encode(prompt(range(len(chunks))))) <= budget
        ):
            ids = list(range(len(chunks)))
            if len(encode(prompt(ids))) > budget:
                raise TokenBudgetExceeded("Full context exceeds budget")
        elif chunks:
            order, links, flags = rank(question, docs, mode, k)
            for i in order:
                if len(ids) >= max(k, len(fixed)):
                    break
                if i in ids:
                    continue
                if len(encode(prompt(ids + [i]))) <= budget:
                    ids.append(i)
                else:
                    flags.append("span_over_budget")
        text = prompt(ids)
        if chunks and not ids:
            flags.append("no_evidence_fits")
        if any(i not in ids or j not in ids for i, j, _ in links):
            flags.append("partial_path")
        return dict(
            prompt=text,
            tokens=len(encode(text)),
            units=units,
            spans=[list(chunks[i][:2]) for i in sorted(ids)],
            sources=sorted(set(chunks[i][0] for i in ids)),
            total_spans=len(chunks),
            flags=sorted(set(flags)),
            links=[
                (chunks[i][0], chunks[j][0], list(b))
                for i, j, b in links
                if i in ids and j in ids
            ],
            mode=mode,
            question=question,
        )
