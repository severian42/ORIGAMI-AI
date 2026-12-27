"""Bounded, supervised binary memory. Rows are prompt pairs, in receiver order."""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
import unicodedata
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def cues(text, tokens):
    """Multiscale exact token keys and character keys for spelling variations."""
    s = " " + " ".join(unicodedata.normalize("NFKC", text).casefold().split()) + " "
    token = Counter(
        tuple(tokens[i : i + n])
        for n in (1, 2, 3, 4)
        for i in range(len(tokens) - n + 1)
    )
    chars = Counter(s[i : i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1))
    return token, chars


@dataclass(frozen=True)
class View:
    pooled: np.ndarray
    last: np.ndarray
    cues: tuple
    tokens: tuple

    def __len__(self):
        return len(self.last)

    def take(self, indices):
        ids = np.asarray(indices, dtype=int)
        return View(
            self.pooled[ids],
            self.last[ids],
            tuple(self.cues[i] for i in ids),
            tuple(self.tokens[i] for i in ids),
        )


def join(*parts):
    parts = [p for p in parts if p is not None]
    return View(
        np.vstack([p.pooled for p in parts]),
        np.vstack([p.last for p in parts]),
        tuple(c for p in parts for c in p.cues),
        tuple(t for p in parts for t in p.tokens),
    )


class Table:
    """Sparse posting lists fitted only to the teaching bank."""

    def __init__(self, refs, field):
        self.field = field
        self.width = len(refs)
        df = Counter()
        for r in refs:
            df.update(r[field].keys())
        self.idf = {k: 1 + math.log((len(refs) + 1) / (1 + n)) for k, n in df.items()}
        self.index = {k: [] for k in df}
        for i, r in enumerate(refs):
            for k, v in self.vector(r):
                self.index[k].append((i, v))

    def vector(self, row):
        v = [
            (k, self.idf[k] * (1 + math.log(n)))
            for k, n in row[self.field].items()
            if k in self.idf
        ]
        scale = math.sqrt(sum(x * x for _, x in v)) or 1
        return [(k, x / scale) for k, x in v]

    def lookup(self, rows):
        result = np.zeros((len(rows), self.width))
        for j, r in enumerate(rows):
            for k, weight in self.vector(r):
                for i, v in self.index[k]:
                    result[j, i] += weight * v
        return result


def targets(n):
    return np.tile([1.0, -1.0], n // 2)


def solve(k, y, paired=True):
    # Squared loss plus an equal penalty on the error of each pair difference.
    # (I + D' D)^-1 = I - D' D / 3 for disjoint two-row contrasts.
    n = len(y)
    regularizer = np.eye(n)
    if paired:
        d = regularizer[::2] - regularizer[1::2]
        regularizer -= d.T @ d / 3
    return np.linalg.solve(k + 0.12 * regularizer, y)


def intervene(hidden, axis, desired, gate, cap):
    """Minimum length change along the actual difference of two unembedding rows."""
    norm2 = float(axis @ axis)
    if not np.isfinite(norm2) or norm2 < 1e-12:
        raise ValueError("Degenerate output axis")
    before = hidden @ axis
    allowed = cap * np.linalg.norm(hidden, axis=1) * math.sqrt(norm2)
    change = np.clip((desired - before) * np.clip(gate, 0, 1), -allowed, allowed)
    after = hidden + (change / norm2)[:, None] * axis
    if not np.isfinite(after).all():
        raise ValueError("Invalid intervention")
    return after


class Memory:
    """Kernel fit to a bounded bank, optionally consolidated to a dense linear map."""

    def __init__(self, view, kind):
        self.kind = kind
        self.removed = []
        if kind == "pruned":
            # Retain one member of each highly redundant neighborhood of pairs.
            # The full verified bank remains available to a future refit.
            x = unit(view.pooled - view.pooled.mean(0))
            sim = (x[::2] @ x[::2].T + x[1::2] @ x[1::2].T) / 2
            np.fill_diagonal(sim, -np.inf)
            for _ in range(len(view) // 8):
                i, j = np.unravel_index(sim.argmax(), sim.shape)
                if sim[i, j] <= 0:
                    break
                self.removed.append(int(j))
                sim[j, :] = sim[:, j] = -np.inf
            view = view.take(
                [i for i in range(len(view)) if i // 2 not in self.removed]
            )
        self.support = len(view)
        self.center = view.pooled.mean(0)
        self.end = view.last.mean(0)
        self.x = self.dense(view)
        self.tables = [] if kind == "compact" else [Table(view.cues, i) for i in (0, 1)]
        y = targets(len(view))
        k = self.kernel(view)[0]
        self.alpha = solve(k, y, kind != "unpaired")
        if kind == "compact":
            # Exact primal form of the dense paired model, no support rows at serving time.
            self.weight = self.x.T @ self.alpha
            self.x = self.alpha = None

    def dense(self, view):
        return np.hstack(
            [
                unit(view.pooled - self.center) * math.sqrt(0.75),
                unit(view.last - self.end) * 0.5,
            ]
        )

    def kernel(self, view):
        dense = self.dense(view) @ self.x.T
        if self.kind == "compact":
            return dense, dense
        token, char = (t.lookup(view.cues) for t in self.tables)
        local = 0.35 * token + 0.65 * char
        if self.kind == "lexical":
            return local, local
        if self.kind == "additive":
            return 0.55 * dense + 0.45 * local, local
        return 0.50 * dense + 0.37 * local + 0.13 * dense * local, local

    def evidence(self, view):
        if self.kind == "compact":
            margin = self.dense(view) @ self.weight
            return margin, np.abs(margin)
        k, local = self.kernel(view)
        margin = k @ self.alpha
        # Evidence strength in the receiver's units, discounted on unfamiliar inputs.
        return margin, np.maximum(k.max(1), local.max(1))

    def read(self, view, axis, cap, *, ablate=None):
        z, strength = self.evidence(view)
        if ablate == "reverse":
            z = -z
        gate = np.clip(7 * np.abs(z) + 0.8 * strength, 0, 1)
        if ablate == "ungated":
            gate = np.ones_like(z)
        if ablate == "off":
            gate = np.zeros_like(z)
        updated = intervene(view.last, axis, 6 * np.tanh(3 * z), gate, cap)
        return updated, z, gate


def evaluate(logits):
    hits = logits * targets(len(logits)) > 0
    # Exact ties go to the first output token.
    hits[::2] |= logits[::2] == 0
    return dict(
        correct=int(hits.sum()), both=int((hits[::2] & hits[1::2]).sum()), n=len(hits)
    )


def authorize(prior, proposal, old):
    """Require a genuine new-skill gain and no lost correct protected answers."""
    b, a = evaluate(prior[old:]), evaluate(proposal[old:])
    good = (prior[:old] >= 0) == (targets(old) > 0)
    bad = (proposal[:old] >= 0) != (targets(old) > 0)
    lost = int((good & bad).sum())
    ok = (
        not lost
        and a["correct"] >= b["correct"]
        and a["both"] >= b["both"]
        and (a["correct"] > b["correct"] or a["both"] > b["both"])
    )
    return dict(accepted=ok, lost=lost, before=b, after=a)


def rank(logits, old):
    cur = evaluate(logits[old:])
    prev = evaluate(logits[:old])
    return (
        cur["correct"] + 2 * cur["both"],
        prev["correct"] + 2 * prev["both"],
        -float(np.logaddexp(0, -logits * targets(len(logits))).mean()),
    )
