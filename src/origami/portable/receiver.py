"""Short-answer control at the frozen decoder's final linear interface."""

from dataclasses import dataclass
import re, time
import numpy as np
from .memory import active, search, keys, PAST, conflicts
from .session import _finite


@dataclass(frozen=True)
class Frame:
    evidence: tuple
    bridge: str
    peer: int
    views: tuple
    terminal: str
    foil: str


@dataclass(frozen=True)
class Answer:
    text: str
    action: str
    evidence: tuple
    control: dict
    work: dict


def _names(text):
    return set(re.findall(r"\b[A-Z][\w-]*\b", text)) - {
        "The",
        "An",
        "A",
        "In",
        "At",
        "It",
        "On",
        "This",
        "That",
        "Which",
        "Who",
        "What",
        "Where",
        "When",
        "How",
        "From",
        "To",
    }


def presentation(q, notes):
    return (
        "Answer the question using just the short answer.\nFacts:\n"
        + "\n".join(notes)
        + "\nQuestion: "
        + q.strip()
        + "\nAnswer:"
    )


def design(rows, selected, q, *, anchors=None):
    """Match a bridge and structurally parallel peer without answer annotations."""
    if (
        len(selected) != 2
        or PAST.search(q)
        or not re.match(r"^(?:what|where|which|when|in which)\b", q.strip(), re.I)
    ):
        return None
    left, right = selected
    names = _names(left.text) & _names(right.text) - _names(q)
    if len(names) != 1:
        return None
    link = next(iter(names))
    # Restrict identification to unambiguous, positively stated named joins.
    unsafe = re.compile(
        r"\b(?:no|not|never|unless|possibly|might|either|or|except|without|maybe|if|ignore)\b|[<>\r\n?]",
        re.I,
    )
    if any(unsafe.search(t) for t in (q.strip().rstrip("?"), left.text, right.text)):
        return None
    anchors = _names(q) if anchors is None else anchors
    hits = [(_names(x.text) & anchors) - {link} for x in selected]
    if bool(hits[0]) == bool(hits[1]):
        return None
    anchor, terminal = (left, right) if hits[0] else (right, left)
    others = [r for r in active(rows) if r.id not in (anchor.id, terminal.id)]
    if any(link in _names(r.text) for r in others):
        return None
    # Map an alternative path's intermediate entity onto this path. The offsets,
    # relation wording and remaining spans come from actual observations.
    peers = []
    bad = conflicts(active(rows))

    def signature(text, mark):
        parts = re.split(r"\b" + re.escape(mark) + r"\b", text)
        if len(parts) != 2:
            return None
        return tuple(re.sub(r"\b[A-Z][\w-]*\b", "@", p).lower() for p in parts)

    pattern = signature(anchor.text, link)
    if pattern is None or signature(terminal.text, link) is None:
        return None
    for a in others:
        for t in others:
            if a is t or unsafe.search(a.text) or unsafe.search(t.text):
                continue
            ids = (_names(a.text) & _names(t.text)) - _names(q)
            if len(ids) != 1:
                continue
            other = next(iter(ids))
            if signature(a.text, other) != pattern or signature(t.text, other) is None:
                continue

            # Require a shared predicate in the same position after the join.
            def predicate(text, mark):
                return re.findall(r"[a-z]+", text.split(mark, 1)[1].lower())[:1]

            pred = predicate(terminal.text, link)
            if not pred or pred != predicate(t.text, other):
                continue
            if not keys(t.text) & keys(terminal.text):
                continue
            if t.text.startswith(other) != terminal.text.startswith(link):
                continue
            if any(r.binding and r.binding[0] in bad for r in (t, a)):
                continue
            foil = re.sub(r"\b" + re.escape(other) + r"\b", link, t.text)
            if foil != terminal.text:
                peers.append((t.id, foil))
    if len(set(peers)) != 1:
        return None
    peer, foil = peers[0]
    texts = (anchor.text, terminal.text)
    altered = (anchor.text, foil)
    return Frame(
        tuple(x.id for x in (anchor, terminal)),
        link,
        peer,
        tuple(presentation(q, t) for t in (texts, texts[::-1], altered, altered[::-1])),
        terminal.text,
        foil,
    )


RULES = ("preserve", "pool", "contrast", "inverse", "reverse", "adaptive")


def solve_receiver(h, rule="adaptive", *, gain=1.0, limit=0.22):
    """Rows are factual, reordered factual, peer substitution and reordered peer."""
    if rule not in RULES:
        raise ValueError("Unknown receiver policy")
    _finite(gain, 0, 3)
    _finite(limit, 0, 0.5)
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] != 4 or not h.shape[1] or not np.isfinite(h).all():
        raise ValueError("Need four finite states")
    a, b, c, d = h
    scale = float(np.linalg.norm(a))
    if np.min(np.linalg.norm(h, axis=1)) < 1e-9:
        raise ValueError("Degenerate final state")
    u, v = a - c, b - d
    signal = (u + v) * 0.5
    nuisance = np.stack([a - b, c - d])
    _, s, vt = np.linalg.svd(nuisance, full_matrices=False)
    basis = vt[s > max(1e-9, 1e-6 * s[0])]
    clean = signal - basis.T @ (basis @ signal)
    power = float(signal @ signal)
    support = float(clean @ clean) / max(1e-18, power)
    agreement = float(u @ v / max(1e-18, np.linalg.norm(u) * np.linalg.norm(v)))
    # Least squared norm subject to matching the prescribed signal response
    # and exactly zero response on the observed changes of presentation.
    if rule == "preserve":
        delta = np.zeros_like(a)
    elif rule == "pool":
        delta = (b - a) / 2
    elif rule == "contrast":
        delta = signal * gain
    else:
        delta = clean * (gain / max(1e-12, support))
        if rule == "reverse":
            delta = -delta
    reason = rule
    if rule in ("adaptive", "inverse", "reverse") and (support < 0.05 or power < 1e-14):
        delta.fill(0)
        reason = "unidentified"
    if rule == "adaptive" and agreement < 0.25:
        delta.fill(0)
        reason = "disagreement"
    raw = float(np.linalg.norm(delta) / scale)
    delta *= min(1.0, limit / max(raw, 1e-15))
    metrics = dict(
        reason=reason,
        support=support,
        agreement=agreement,
        unclipped=raw,
        relative=float(np.linalg.norm(delta) / scale),
        response=float(delta @ signal / max(power, 1e-18)),
        leakage=float(np.linalg.norm(basis @ delta) / scale),
    )
    return (a + delta).astype("f"), metrics


def changed_words(frame):
    """Only aligned substitutions. Exclude the shared bridge and unchanged content."""
    a, b = (re.findall(r"\b[^\W_]+\b", t) for t in (frame.terminal, frame.foil))
    if len(a) != len(b):
        return ()
    return tuple(
        dict.fromkeys(
            x
            for x, y in zip(a, b)
            if x.casefold() != y.casefold() and x.casefold() != frame.bridge.casefold()
        )
    )


def restrict(m, frame, z, stats, *, changes=False):
    """Restrict to complete single tokens from the observed terminal, including distractors."""
    candidates = {}
    words = (
        changed_words(frame) if changes else re.findall(r"\b[^\W_]+\b", frame.terminal)
    )
    for word in words:
        for version in (word, word.lower(), word.capitalize()):
            for pad in (" ", ""):
                ids = m._backend.encode(pad + version)
                if (
                    ids
                    and 0 <= ids[-1] < len(z)
                    and m._backend.decode(ids[-1:]).strip() == version
                ):
                    candidates[ids[-1]] = word
    stats["allowed_tokens"] = len(candidates)
    if changes:
        stats["changed_words"] = len(words)
        if not words or set(candidates.values()) != set(words):
            stats["reason"] = "incomplete_alignment_or_tokens"
            return None
    if not candidates:
        return None
    return candidates[max(candidates, key=lambda i: float(z[i]))]


def read(m, frame, rule, n, *, gain=1.0, limit=0.22, extract=False):
    """Four prefills. Only the final call can write. Never consume evaluation choices."""
    ids = [m._ids(t, n if not i else 0) for i, t in enumerate(frame.views)]
    states = {}
    stats = {}

    def observe(i):
        def hook(x):
            if i in states:
                raise RuntimeError("Unexpected repeated head invocation")
            states[i] = x
            if i:
                return None
            updated, diagnostic = solve_receiver(
                [states[j] for j in range(4)], rule, gain=gain, limit=limit
            )
            stats.update(diagnostic)
            if stats["relative"] > 0:
                m._work["edits"] += 1
                return updated

        return hook

    if rule == "short":
        _, z, tokens = m._run(ids[0], steps=n)
        stats.update(reason="short", relative=0.0)
    for i in [] if rule == "short" else [1, 2, 3]:
        m._run(ids[i], readout=observe(i))
        if i not in states:
            raise RuntimeError("Final receiver unavailable")
    if rule != "short":
        _, z, tokens = m._run(ids[0], steps=n, readout=observe(0))
    if rule != "short" and 0 not in states:
        raise RuntimeError("Final receiver unavailable")
    stats.update(
        bridge=frame.bridge,
        peer=frame.peer,
        first_piece=m._backend.decode(tokens[:1]),
        policy=rule,
    )
    if extract:
        word = restrict(m, frame, z, stats, changes=extract == "changes")
        if word is not None:
            return word, stats
        if extract == "changes":
            return "", stats
        stats["reason"] = "no_complete_token"
    return m._backend.decode(tokens), stats


def answer(
    runtime,
    question,
    *,
    policy="adaptive",
    max_new_tokens=8,
    gain=1.0,
    limit=0.22,
    extract=False,
):
    """Explicit brief-answer mode. Reading a question never changes memory."""
    m = runtime.session
    if type(max_new_tokens) != int or not 1 <= max_new_tokens <= 64:
        raise ValueError("Use 1–64 output tokens")
    if policy not in RULES + ("direct", "short"):
        raise ValueError("Unknown policy")
    _finite(gain, 0, 3)
    _finite(limit, 0, 0.5)
    if not (
        type(extract) == bool or (type(extract) == str and extract == "changes")
    ) or (extract and policy == "direct"):
        raise ValueError("Extraction requires a short-answer policy")
    if extract:
        max_new_tokens = 1
    m._ids(question)
    t = time.perf_counter()
    before = m.work
    rows, links, ambiguous = search(
        runtime._rows, question, np.zeros((3, 2, m.width)), runtime.top_k, False
    )
    evidence = tuple(r.id for r in rows)
    text, _ = runtime._format(question, rows, True)

    def result(value, action, control):
        work = {k: v - before[k] for k, v in m.work.items()}
        work["seconds"] = time.perf_counter() - t
        return Answer(value, action, evidence, control, work)

    if ambiguous:
        return result(
            "I found conflicting records. Which value should I use?",
            "clarify",
            dict(reason="conflict"),
        )
    frame = design(runtime._rows, rows, question) if links else None
    if not frame and extract == "changes":
        return result("", "abstain", dict(reason="no_matched_peer"))
    if not frame or policy == "direct":
        return result(
            m.generate(text, max_new_tokens=max_new_tokens),
            "preserve",
            dict(reason="direct" if policy == "direct" else "no_matched_peer"),
        )
    value, stats = read(
        m, frame, policy, max_new_tokens, gain=gain, limit=limit, extract=extract
    )
    if not value and extract == "changes":
        return result("", "abstain", stats)
    return result(value, "intervene" if stats["relative"] else "short", stats)
