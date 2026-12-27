"""Local, provenance-aware observation acquisition for binary Evolve tasks."""

from __future__ import annotations
import csv, io, json, math, re, hashlib
from dataclasses import dataclass
from pathlib import Path
from .job import _key


def _text(x):
    if (
        not isinstance(x, str)
        or not x.strip()
        or len(x) > 256
        or any(not c.isprintable() for c in x)
    ):
        raise ValueError("Use short, non-empty printable identifiers and phrases")
    return x.strip()


def _terms(s):
    return tuple(re.findall(r"[\w]+(?:[-'][\w]+)*", s.casefold()))


def _has(words, phrase):
    return any(
        words[i : i + len(phrase)] == phrase
        for i in range(len(words) - len(phrase) + 1)
    )


def _phrases(values):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 32:
        raise ValueError("Use 1 to 32 phrases")
    out = tuple(_terms(_text(v)) for v in values)
    if not all(out):
        raise ValueError("Empty phrase")
    return out


@dataclass(frozen=True)
class EvidenceSource:
    """One approved export. Replicas share an origin. Calibration uses independent historical cases."""

    name: str
    path: str | Path
    origin: str
    correct: int
    total: int
    cost: int = 1

    def __post_init__(self):
        for s in (self.name, self.origin):
            if _text(s) != s:
                raise ValueError("Trim source identifiers")
        if (
            any(type(i) != int for i in (self.correct, self.total, self.cost))
            or not 0 <= self.correct <= self.total <= 10**7
            or not 1 <= self.cost <= 10000
        ):
            raise ValueError("Invalid historical counts or cost")

    @property
    def weight(self):
        """Non-negative smoothed reliability weight. Untrusted sources cannot cast a vote."""
        return (
            max(0.0, math.log((self.correct + 1) / (self.total - self.correct + 1)))
            if self.total >= 4
            else 0.0
        )


@dataclass(frozen=True)
class Discovery:
    """Decision before independent verification. A heuristic margin is not a probability."""

    scope: str
    subject: str
    answer: str | None
    reason: str
    spent: int
    margin: float
    trace: tuple
    snapshot: str


def _records(path, raw):
    fmt = path.suffix.lower()
    text = raw.decode("utf-8-sig")
    if fmt in (".md", ".txt"):
        # One self-contained assertion per line. Never carry a heading into another account.
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                yield i, None, line
        return
    if fmt == ".csv":
        itr = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if not itr.fieldnames or len(set(itr.fieldnames)) != len(itr.fieldnames):
            raise ValueError("Expected unique CSV headers")
    elif fmt == ".jsonl":
        itr = (json.loads(s) for s in text.splitlines())
    else:
        raise ValueError("Use Markdown, plain text, CSV or JSONL")
    for i, row in enumerate(itr, 1):
        if (
            not isinstance(row, dict)
            or None in row
            or not isinstance(row.get("text"), str)
        ):
            raise ValueError("Expected subject and text fields")
        yield i, _text(row.get("subject")), row["text"]


class EvidenceInquiry:
    """Search a bounded local snapshot. Admission to a lesson requires repeat external checks."""

    def __init__(self, sources, *, scope, topic, choices, extract=None):
        self.scope = _text(scope)
        self._topic = _phrases(topic)
        if (
            not isinstance(choices, dict)
            or len(choices) != 2
            or not all(_text(k) for k in choices)
        ):
            raise ValueError("Supply two answer strings and their distinct phrases")
        self._choices = {k: _phrases(v) for k, v in choices.items()}
        a, b = self._choices.values()
        if set(a) & set(b):
            raise ValueError("Ambiguous phrases")
        if extract is not None and not callable(extract):
            raise ValueError("Expected a local extractor")
        self._extract = extract
        if not isinstance(sources, (list, tuple)) or not 1 <= len(sources) <= 64:
            raise ValueError("Use 1 to 64 approved snapshots")
        self._sources = {}
        self._index = {}
        self._confirmed = {}
        self._revoked = set()
        self._events = set()
        self._tickets = {}
        self.size = 0
        self.records = 0
        hashes = []
        roots = {}
        for s in sources:
            if not isinstance(s, EvidenceSource) or s.name in self._sources:
                raise ValueError("Expected unique source names")
            path = Path(s.path)
            if path.is_symlink() or not path.is_file():
                raise ValueError("Expected a regular local file")
            with path.open("rb") as f:
                raw = f.read(4194305)
            self.size += len(raw)
            if len(raw) > 4194304 or self.size > 16777216:
                raise ValueError("Oversized evidence export")
            digest = hashlib.sha256(raw).hexdigest()
            if roots.setdefault(digest, s.origin) != s.origin:
                raise ValueError("Copies must share one origin")
            hashes.append((s.name, s.origin, digest, s.cost, s.correct, s.total))
            self._sources[s.name] = s
            for i, key, line in _records(path, raw):
                self.records += 1
                if self.records > 50000 or len(line) > 4096:
                    raise ValueError("Too many or oversized records")
                words = _terms(line)
                if not any(_has(words, t) for t in self._topic):
                    continue
                for k in set(words) if key is None else {_terms(key)}:
                    self._index.setdefault(k, {}).setdefault(s.name, []).append(
                        (i, key, line, words)
                    )
        self.snapshot = _key([sorted(hashes), self.scope, self._topic, self._choices])

    def _claim(self, key, line, words, subject):
        if self._extract is not None:
            a = self._extract(subject, line)
            if a is not None and a not in self._choices:
                raise ValueError("Unknown extracted answer")
            return a
        if key is None:
            # Plain text must begin with the exact subject, then a separator.
            if (
                not line.lstrip(" *-#\t")
                .casefold()
                .startswith(subject.casefold() + ":")
            ):
                return None
            line = line.lstrip(" *-#\t")[len(subject) + 1 :]
            words = _terms(line)
        if any(c in line for c in '?!"“”') or re.search(
            r"\b(no|never|not|old|maybe|previously|instead|ignore|cancelled|if|former|without|used to|\w+n['’]t)\b",
            line,
            re.I,
        ):
            return None
        hits = [
            label
            for label, aliases in self._choices.items()
            if any(_has(words, a) for a in aliases)
        ]
        return hits[0] if len(hits) == 1 else None

    def investigate(self, subject, *, budget=4, minimum=1.0):
        """Select relevant origins by expected signed evidence per cost. Abstain if unexamined votes could tie."""
        subject = _text(subject)
        terms = _terms(subject)
        if (
            not terms
            or type(budget) != int
            or not 0 <= budget <= 100000
            or type(minimum) not in (int, float)
            or not 0 < minimum <= 100
        ):
            raise ValueError("Check subject, positive margin and integer budget")
        groups = {}
        for k in (terms, terms[0]):
            for name, entries in self._index.get(k, {}).items():
                s = self._sources[name]
                matches = [
                    r
                    for r in entries
                    if (
                        r[1].casefold() == subject.casefold()
                        if r[1]
                        else _has(r[3], terms)
                    )
                ]
                if matches and s.weight:
                    groups.setdefault(s.origin, []).append((s, matches))
        schedule = []
        for root, replicas in groups.items():
            # Inspect the entire matched origin as one unit. Copies cannot outvote a contradiction.
            cost = sum(s.cost for s, _ in replicas)
            w = min(s.weight for s, _ in replicas)
            schedule.append((w * math.tanh(w / 2) / cost, root, w, cost, replicas))
        pending = sum(row[2] for row in schedule)
        margin = 0.0
        spent = 0
        trace = []
        support = [0, 0]
        labels = list(self._choices)
        for _, root, w, cost, replicas in sorted(schedule, key=lambda v: (-v[0], v[1])):
            if cost + spent > budget:
                continue
            pending = max(0.0, pending - w)
            spent += cost
            hits = set()
            refs = []
            for s, rows in replicas:
                for i, key, line, words in rows:
                    a = self._claim(key, line, words, subject)
                    if a is not None:
                        hits.add(a)
                    refs.append((s.name, i, a))
            vote = next(iter(hits)) if len(hits) == 1 else None
            if vote is not None:
                j = labels.index(vote)
                margin += w * (1 - 2 * j)
                support[j] += 1
            trace.append((root, cost, w, vote, tuple(refs)))
            if support[int(margin < 0)] >= 2 and abs(margin) - pending >= minimum:
                break
        j = int(margin < 0)
        ok = support[j] >= 2 and abs(margin) - pending >= minimum
        reason = "supported" if ok else ("budget" if pending > 1e-8 else "unresolved")
        result = Discovery(
            self.scope,
            subject,
            labels[j] if ok else None,
            reason,
            spent,
            margin,
            tuple(trace),
            self.snapshot,
        )
        if ok:
            self._tickets[subject.casefold()] = result
        return result

    def confirm(self, discovery, event, *, verify):
        """Submit a frozen proposal to one external event. A failed check quarantines this subject."""
        if (
            not isinstance(discovery, Discovery)
            or self._tickets.get(discovery.subject.casefold()) is not discovery
        ):
            raise ValueError("Use this inquiry's own supported discovery")
        key = discovery.subject.casefold()
        if key in self._revoked:
            raise ValueError("Subject quarantined. Re-investigate a new snapshot")
        e = _text(event).casefold()
        if e in self._events:
            raise ValueError("Duplicate confirmation event")
        self._events.add(e)
        try:
            passed = (
                verify(discovery.scope, discovery.subject, event, discovery.answer)
                is True
            )
        except BaseException:
            self._revoked.add(key)
            raise
        if not passed:
            self._revoked.add(key)
            return False
        self._confirmed.setdefault(key, []).append(discovery)
        return self.ready(discovery.subject)

    def ready(self, subject):
        key = _text(subject).casefold()
        items = self._confirmed.get(key, [])
        return (
            key not in self._revoked
            and len(items) >= 2
            and len({d.answer for d in items}) == 1
        )

    def lessons(self, render):
        """Rehearse the currently approved set. Reject duplicated prompts, even across accounts."""
        rows = {}
        for key, items in sorted(self._confirmed.items()):
            if not self.ready(key):
                continue
            prompts = render(items[0].subject)
            if not isinstance(prompts, (tuple, list)) or not 1 <= len(prompts) <= 32:
                raise ValueError("Supply 1 to 32 training prompts per subject")
            for p in prompts:
                if (
                    not isinstance(p, str)
                    or not p.strip()
                    or p in rows
                    or len(rows) >= 512
                ):
                    raise ValueError("Repeated, invalid or excessive lessons")
                rows[p] = items[0].answer
        return rows
