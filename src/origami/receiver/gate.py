"""Frozen, label-free source competition. A link is a hypothesis about a task."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math, re
import numpy as np
from ..free.context import PAST, CURRENT, NEG, terms


METHODS = ("native", "text", "no_norm", "no_link", "shift", "entity", "hop", "all")
NON_NAMES = set(
    "where when why what how which who did does is are were was do would will has had after before if a an the at as in from on of for to by using per give name can identify tell now this that during latest current originally originally whose please based according".split()
)
TEMP = set(
    "initial initially original originally first earliest now currently still latest current final today previous previously present".split()
)


def names(t):
    return {
        w.casefold()
        for w in re.findall(r"\b[\w'-]+", t)
        if (w[:1].isupper() or any(c.isdigit() for c in w))
        and w.casefold() not in NON_NAMES
        and len(w) > 1
    }


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def affinities(e, texts):
    """One embedding-table gather. No decoder layers or trained retrieval weights."""
    if e.adapter is not None:
        raise ValueError("Requires a frozen base without adapter")
    ids = [e.encode(" " + s.strip())[:96] or [0] for s in texts]
    indices = np.concatenate(ids)
    mx = e.mx
    z = e.net.model.embed_tokens(mx.array(indices))
    z = z.astype(mx.float32)
    e.sync(z)
    vectors = norm(np.asarray(z))
    starts = np.cumsum([0] + [len(s) for s in ids[:-1]])
    means = (
        np.add.reduceat(vectors, starts, axis=0)
        / np.array([len(s) for s in ids])[:, None]
    )
    unit = norm(means - means.mean(axis=0))
    gram = unit @ unit.T
    if not np.isfinite(gram).all():
        raise FloatingPointError("Invalid native affinities")
    return gram, len(indices)


def lexical(text):
    return (terms(text) | names(text)) - TEMP


def scope(question, docs):
    q = lexical(question)
    ts = [lexical(d) for d in docs]
    freq = Counter(t for a in ts for t in a)
    entities = names(question) & q & freq.keys()
    # Ignore generic headings appearing as capitalized tokens in most records.
    subject = {t for t in entities if freq[t] <= max(2, 0.8 * len(ts))}
    if not subject:
        subject = set(entities)
    return q, ts, freq, subject


def version_ids(question, docs, subject, ts):
    """Collapse only matched frames. Keep uncertain or negated alternatives."""
    past = bool(PAST.search(question))
    latest = bool(CURRENT.search(question))
    if past == latest or not subject:
        return set()
    frames = defaultdict(list)
    for i, d in enumerate(docs):
        if (
            not subject & ts[i]
            or NEG.search(d)
            or re.search(r"\b(propos\w+|maybe|if|would|planned|reject\w*)\b", d, re.I)
        ):
            continue
        words = re.findall(r"[\w'-]+", d.casefold())
        if not 4 <= len(words) <= 28:
            continue
        for j, t in enumerate(words):
            if t in ts[i] & lexical(question):
                continue
            frames[tuple(words[:j] + [None] + words[j + 1 :])].append(i)
    older = set()
    for group in frames.values():
        if len(group) >= 2:
            older.update(group[1:] if past else group[:-1])
    return older


@dataclass
class Selection:
    ids: list
    trace: dict


def select(question, docs, k, method, *, engine=None, geometry=None):
    if method not in METHODS:
        raise ValueError("Unknown selector")
    n = len(docs)
    if not n or method == "all":
        return Selection(list(range(n)), {})
    q, ts, freq, subject = scope(question, docs)
    weights = {x: math.log((n + 1) / (c + 0.5)) + 0.45 for x, c in freq.items()}

    def mass(s):
        return math.fsum(weights[t] for t in sorted(s) if t in weights)

    raw = [mass(a & q) / (1 + len(a) * 0.01) for a in ts]
    roots = [i for i in range(n) if subject & ts[i]]
    past = bool(PAST.search(question))
    current = bool(CURRENT.search(question))

    def rec(i):
        return (n - i - 1 if past else i) / max(n - 1, 1)

    def lexical_rank(i):
        return (len(subject & ts[i]), raw[i], rec(i) if current or past else -i)

    ordered = sorted(range(n), key=lexical_rank, reverse=True)
    if method in ("entity", "hop"):
        # Strong direct rival. Name filter, query coverage, time preference, cutoff.
        ranked = sorted(
            roots or ordered,
            key=lambda i: raw[i] * (1 + 0.25 * rec(i) * (current or past)),
            reverse=True,
        )
        ids = [i for i in ranked if raw[i] >= 0.6 * raw[ranked[0]]]
        if method == "hop":
            # Conventional entity expansion, with identical question-dependent version eligibility.
            retired = version_ids(question, docs, subject, ts)
            ids = [i for i in ids if i not in retired] or ids[:1]
            seeds = set().union(*(names(docs[i]) for i in ids[:k])) - q
            extra = sorted(
                [
                    i
                    for i in ordered
                    if i not in ids and i not in retired and ts[i] & seeds
                ],
                key=lambda i: raw[i] + mass(ts[i] & seeds),
                reverse=True,
            )
            ids = (
                (ids[:1] + extra[:1] + ids[1:] + extra[1:])
                if len(subject) <= 1
                else ids + extra
            )
        return Selection(ids[:k], dict(subject=sorted(subject)))
    # Bound memory even for long histories. Search direct and indirect sources.
    if n > 32:
        frontier = set().union(*(names(docs[i]) for i in ordered[:6])) - q
        indirect = sorted(
            range(n), key=lambda i: (mass(ts[i] & frontier), raw[i]), reverse=True
        )
        pool = list(dict.fromkeys(ordered[:20] + indirect[:12]))
    else:
        pool = list(range(n))
    size = len(pool)
    changed = version_ids(question, docs, subject, ts)
    cost = 0
    if method == "text":
        gram = np.zeros((size + 1, size + 1))
    else:
        if geometry is None:
            if engine is None:
                raise ValueError("Use text mode without a local model")
            gram, cost = affinities(engine, [question] + [docs[i] for i in pool])
        else:
            gram = np.asarray(geometry, float)
        if gram.shape != (size + 1, size + 1) or not np.isfinite(gram).all():
            raise ValueError("Invalid geometry")
        if method == "shift":
            perm = [0] + list(range(2, size + 1)) + [1]
            gram = gram[np.ix_(perm, perm)]
    lookup = {i: j + 1 for j, i in enumerate(pool)}
    # Within-slate, centered query alignment. The embedding term is bounded.
    align = {i: float(np.clip(gram[0, lookup[i]] - 0.0, -1, 1)) for i in pool}
    maxraw = max(max(raw), 1e-8)
    named = [names(d) for d in docs]
    concept = q - subject
    unique = {i: ts[i] & subject for i in pool}
    active = [i for i in pool if i not in changed]
    if not active:
        active = pool
    seed = [i for i in active if unique[i]] or sorted(
        active, key=lexical_rank, reverse=True
    )[:2]
    direct = {
        i: raw[i] / maxraw
        + 0.7 * bool(unique[i])
        + 0.32 * align[i]
        + 0.12 * rec(i) * (past or current)
        for i in active
    }
    links = {}
    activation = {}
    competition = {}
    for i in active:
        best = (0.0, None, ())
        if method != "no_link":
            for j in seed:
                if j == i:
                    continue
                shared = (ts[i] & ts[j]) - q
                if not shared:
                    continue
                proper = shared & (named[i] | named[j])
                rare = max((weights[t] for t in shared), default=0)
                fresh = bool((ts[i] - ts[j]) & concept)
                # Avoid importing a partner through a shared predicate alone.
                if not proper and not fresh:
                    continue
                specificity = min(1.0, rare / (math.log((n + 1) / 2.5) + 0.45))
                gain = (
                    0.98 * bool(proper)
                    + 0.42 * fresh
                    + 0.20 * max(0, float(gram[lookup[i], lookup[j]]))
                ) * specificity
                gain *= min(1.0, max(0, direct[j]))
                if gain > best[0]:
                    best = (gain, j, tuple(sorted(proper or shared)))
        links[i] = best
        drive = max(0.0, direct[i]) + best[0]
        rivals = 0.0
        if roots and not unique[i]:
            # Competing subjects sharing query predicates inhibit each other unless
            # the source adds a supported bridge. No attention-state mutation.
            rivals = 0.75 + max(
                (
                    mass(ts[i] & ts[j] & concept) / max(mass(ts[j] & concept), 0.4)
                    for j in seed
                ),
                default=0,
            )
            rivals *= max(0.0, 1 - min(1.0, best[0] / 0.8))
        competition[i] = rivals
        activation[i] = drive / (1.0 + (0 if method == "no_norm" else 1.4 * rivals))
    best = max(activation.values())
    ranked = sorted(active, key=lambda i: (activation[i], raw[i], -i), reverse=True)
    selected = []
    for i in ranked:
        if len(selected) >= k:
            break
        if selected and activation[i] < best * 0.39:
            continue
        partner = links[i][1]
        if (
            roots
            and not unique[i]
            and partner is not None
            and partner not in selected
            and k > 1
        ):
            selected.append(partner)
        if len(selected) < k and i not in selected:
            selected.append(i)
    # When both sides of a comparison are named, reserve a slot for each.
    if 1 < len(subject) <= k:
        required = []
        for name in sorted(subject, key=lambda s: (freq[s], s)):
            matches = [i for i in ranked if name in ts[i]]
            if matches and not any(name in ts[j] for j in required):
                required.append(matches[0])
        selected = list(dict.fromkeys(required + selected))[:k]
    if not roots and best <= 0:
        selected = ordered[:k]
    trace = dict(
        subject=sorted(subject),
        versions=sorted(changed),
        lookup_tokens=cost,
        flags=(["no_named_anchor"] if not subject else [])
        + (["negative_evidence"] if any(NEG.search(docs[x]) for x in selected) else []),
        candidates=[
            dict(
                index=i,
                level=float(activation[i]),
                alignment=align[i],
                opposition=float(competition[i]),
                bridge=links[i][1],
                via=list(links[i][2]),
            )
            for i in ranked
        ],
    )
    return Selection(selected, trace)
