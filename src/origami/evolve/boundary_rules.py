"""Bounded search over response changes. No task or application vocabulary."""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import re, unicodedata
import numpy as np
from .engram_memory import Table, unit


def text_keys(s):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold())[:512]
    return set(zip(words)) | set(zip(words, words[1:]))


def _fires(keys, clause):
    return all(term in keys for term in clause)


def vocabulary(old, new, feature_order="short"):
    """Only keep features that survive the paired rewording. Fit on probe text only."""
    n = len(new)
    x = [text_keys(s) for s in old]
    y = [text_keys(s) for s in new]
    count = Counter(k for row in y for k in row)
    candidates = []
    for k, freq in count.items():
        if not 0.12 <= freq / n <= 0.88:
            continue
        instability = sum((k in a) != (k in b) for a, b in zip(x, y))
        if instability > n // 10:
            continue
        candidates.append((instability, len(k), abs(n - 2 * freq), k))
    ordered = sorted(candidates)
    if feature_order == "mixed":
        # Same total budget. Interleave widths, allowing either to fill spare slots.
        groups = [[p for p in ordered if p[1] == k] for k in (1, 2)]
        ordered = [g[j] for j in range(32) for g in groups if j < len(g)]
    atoms = [p[-1] for p in ordered[:32]]
    clauses = [(a,) for a in atoms] + list(combinations(atoms, 2))
    active = [[False] * n, [True] * n]
    names = [None, ()]
    for clause in clauses:
        mask = [_fires(row, clause) for row in y]
        if max(2, (n + 7) // 8) <= sum(mask) < n:
            names.append(clause)
            active.append(mask)
    return names, np.array(active, dtype=bool)


def grammar_vote(names):
    return (
        lambda text: sum(_fires(text, c) for c in names if c is not None)
        > len(names) / 2
    )


def scores(view):
    """A dense receiver and a sparse spelling control with training-only statistics."""
    x = unit(view.pooled - view.pooled.mean(0))
    z = unit(view.last - view.last.mean(0))
    return x, z, Table(view.cues, 0), Table(view.cues, 1)


class Similarity:
    def __init__(self, view):
        self.center = view.pooled.mean(0)
        self.end = view.last.mean(0)
        self.x, self.z, self.tok, self.char = scores(view)

    def kernels(self, view):
        h = (
            0.75 * unit(view.pooled - self.center) @ self.x.T
            + 0.25 * unit(view.last - self.end) @ self.z.T
        )
        l = 0.35 * self.tok.lookup(view.cues) + 0.65 * self.char.lookup(view.cues)
        return 0.5 * h + 0.37 * l + 0.13 * h * l, l, h


def neighbors(kernel):
    k = kernel.copy()
    np.fill_diagonal(k, -np.inf)
    return np.argsort(-k, axis=1, kind="stable")[:, :3]


def kind(mask, peers):
    if not mask.any():
        return "wording", 0.0
    discord = float((~mask[peers[mask]]).mean())
    if discord >= 0.32:
        return "exception", discord
    if discord <= 0.16:
        return "rule", discord
    return "uncertain", discord


def interrogate(hypotheses, similarity, peers, budget, query, active=True):
    """Split distinct predicted change sets, then inspect nearby counterfactuals."""
    candidates = np.unique(hypotheses, axis=0)
    picked = []
    changed = []
    n = similarity.shape[0]
    for step in range(budget):
        if not active:
            choice = step
        else:
            if picked:
                distance = 1 - similarity[:, picked].max(1)
            else:
                distance = np.zeros(n)
            if len(candidates) > 1:
                freq = candidates.mean(0)
                gain = 4 * freq * (1 - freq)
            else:
                gain = np.zeros(n)
            score = gain + 0.06 * distance
            if changed and changed[-1]:
                score[peers[picked[-1]]] += 0.22
            score[picked] = -np.inf
            choice = int(score.argmax())
        d = query(choice)
        picked.append(choice)
        changed.append(d)
        candidates = candidates[candidates[:, choice] == d]
    return np.array(picked), np.asarray(changed, dtype=bool), len(candidates)


@dataclass
class Change:
    method: str
    clauses: tuple = ()
    reference: object = None
    weights: object = None
    channel: int = 0

    def apply(self, requests, view):
        if self.method == "preserve":
            return np.zeros(len(requests), dtype=bool)
        if self.method == "tree":
            return np.array(
                [descend(self.reference, text_keys(s)) for s in requests], dtype=bool
            )
        if self.method == "sparse":
            vote = grammar_vote(self.clauses)
            return np.array([vote(text_keys(s)) for s in requests], dtype=bool)
        return self.reference.kernels(view)[self.channel] @ self.weights > 0


def cart(names, masks, indices, d):
    """Depth-two Gini baseline on the same candidate words and adjacent pairs."""
    ids = [i for i, a in enumerate(names) if a and len(a) == 1]

    def grow(rows, depth):
        pos = int(d[rows].sum())
        if depth == 2 or pos == 0 or pos == len(rows):
            return pos * 2 > len(rows)

        def impurity(r):
            if not len(r):
                return 0
            y = int(d[r].sum())
            return y * (len(r) - y) / len(r)

        best = None
        for j in ids:
            side = masks[j, indices[rows]]
            l, r = rows[~side], rows[side]
            if not len(l) or not len(r):
                continue
            loss = impurity(l) + impurity(r)
            if best is None or loss < best[0]:
                best = (loss, j, l, r)
        if best is None:
            return pos * 2 > len(rows)
        _, j, l, r = best
        return (names[j][0], grow(l, depth + 1), grow(r, depth + 1))

    return grow(np.arange(len(d)), 0)


def descend(node, keys):
    while isinstance(node, tuple):
        node = node[2 if node[0] in keys else 1]
    return node


def learn(
    old, new, features, review, budget, strategy, forced=None, feature_order="short"
):
    """Return an estimated edit and diagnosis before examining protection outcomes."""
    if strategy not in (
        "adaptive",
        "passive",
        "lexical",
        "kernel",
        "dense",
        "single",
        "scrambled",
        "tree",
    ):
        raise ValueError("Unknown policy")
    n = len(new)
    before = features.take(range(n))
    after = features.take(range(n, 2 * n))
    dictionary, masks = vocabulary(old, new, feature_order)
    factory = getattr(features, "similarity_factory", Similarity)
    af = factory(after)
    now = af.kernels(after)
    previous = factory(before).kernels(before)
    channel = 1 if strategy == "lexical" else 2 if strategy == "dense" else 0
    sim = (now[channel] + previous[channel]) * 0.5
    peers = neighbors(sim)
    if forced is None:
        indices, d, versions = interrogate(
            masks, sim, peers, budget, review, strategy != "passive"
        )
    else:
        indices, d = forced
        versions = len(np.unique(masks[(masks[:, indices] == d).all(1)], axis=0))
    if strategy == "scrambled":
        peers = np.random.default_rng(6419).permutation(peers, axis=0)
    errors = np.sum(masks[:, indices] != d, axis=1)
    if strategy == "single":
        errors = errors.copy()
        for i, c in enumerate(dictionary):
            if c and len(c) > 1:
                errors[i] = budget + 1
    pool = np.flatnonzero(errors == min(errors))
    width = min(len(dictionary[i] or ()) for i in pool)
    clauses = tuple(dictionary[i] for i in pool if len(dictionary[i] or ()) == width)
    fallback = Change("preserve")
    if not d.any():
        change = fallback
    elif strategy == "tree":
        change = Change("tree", reference=cart(dictionary, masks, indices, d))
    elif strategy in ("kernel", "dense") or (min(errors) > 0 and strategy != "single"):
        z = now[channel][:, indices][indices]
        w = np.linalg.solve(z + 0.08 * np.eye(len(d)), np.where(d, 1.0, -1.0))
        alpha = np.zeros(n)
        alpha[indices] = w
        change = Change("ridge", reference=af, weights=alpha, channel=channel)
    else:
        change = Change("sparse", clauses)
    mask = change.apply(new, after)
    label, discord = kind(mask, peers)
    reason = None
    if strategy not in ("kernel", "dense", "single", "tree"):
        if not d.any() and versions > 1:
            reason = "untested alternative"
        if versions > 1 and d.any():
            possible = [kind(a, peers)[0] for a in masks[errors == 0]]
            if len(set(possible)) > 1:
                reason = "incompatible explanations"
    if d.any() and not mask.any():
        reason = "empty change"
    if reason:
        label = "uncertain"
    return change, dict(
        kind=label,
        discord=discord,
        reason=reason,
        probes=indices.tolist(),
        changed=int(d.sum()),
        effects=d.astype(int).tolist(),
        versions=versions,
        method=change.method,
        estimated=int(mask.sum()),
        support=mask.astype(int).tolist(),
        peers=peers.tolist(),
        clauses=len(clauses),
        unmodeled=int(min(errors)),
    )
