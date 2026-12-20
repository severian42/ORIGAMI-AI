"""A change detector and a context-gated extension of the six-role memory."""

import numpy as np

if __package__:
    from .relational_memory import (
        BANK,
        NEIGHBORS,
        INDEX,
        likelihood,
        moments,
        _contract,
    )
else:
    from relational_memory import BANK, NEIGHBORS, INDEX, likelihood, moments, _contract

GATES = np.flatnonzero(np.count_nonzero(BANK, axis=1) == 1)
PAIRS = np.flatnonzero(np.count_nonzero(BANK, axis=1) == 2)


def _hypotheses():
    # two disjoint signed pairs; the canonical sign of the gate fixes branch order
    masks = BANK[PAIRS] != 0
    disjoint = ~(masks.astype(int) @ masks.astype(int).T).astype(bool)
    out = []
    for j, g in enumerate(GATES):
        ok = ~masks[:, np.argmax(BANK[g])]
        x, y = np.where(disjoint & ok[:, None] & ok[None, :])
        for s, t in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            out.append(np.stack([np.full(len(x), j), 2 * x + s, 2 * y + t], axis=1))
    return np.vstack(out)


HYP = _hypotheses()


def _parts(x):
    a = (1 + moments(x, GATES).T) * 0.5
    b = moments(x, PAIRS).T
    return a, np.stack([b, -b], axis=1).reshape(-1, len(x))


def _scores(a, b, r):
    g = a[r[:, 0]]
    return g * b[r[:, 1]] + (1 - g) * b[r[:, 2]]


def _branch_edits(rule):
    a, u, v = rule
    used = (BANK[GATES[a]] + BANK[PAIRS[u // 2]] + BANK[PAIRS[v // 2]]) > 0
    empty = np.flatnonzero(~used).item()
    out = [rule]
    for col in [1, 2]:
        t = rule[col]
        old = BANK[PAIRS[t // 2]]
        for k in np.flatnonzero(old):
            for h in [1, 2, 3]:
                w = old.copy()
                w[k] = 0
                w[empty] = h
                q = rule.copy()
                q[col] = 2 * int(np.searchsorted(PAIRS, INDEX[tuple(w)])) + t % 2
                out.append(q)
    return np.array(out)


class ContextMemory:
    """Compare product and gated hypotheses without seeing a change flag.

    shortlist=None for exhaustive maximum penalized likelihood. A finite shortlist
    applies Jensen's lower bound before exact rescoring. The bound ranks candidates
    but cannot certify that the optimum survives the pruning.
    """

    def __init__(self, shortlist=512, noise=0.1):
        if not 0 < noise < 0.5 or (
            shortlist is not None and (not isinstance(shortlist, int) or shortlist < 1)
        ):
            raise ValueError("invalid settings")
        self.noise = noise
        self.shortlist = shortlist

    def fit(self, x, y):
        ll = likelihood(x, y, np.arange(len(BANK)), self.noise)
        self.old, self.sign = np.unravel_index(ll.argmax(), ll.shape)
        self.product_score = float(ll.max() - np.log(ll.size))
        a, b = _parts(x)
        t = (1 - 2 * self.noise) * np.asarray(y)
        pool = HYP
        if self.shortlist is not None and self.shortlist < len(pool):
            L = np.log1p(t * b)
            left = a @ L.T
            right = (1 - a) @ L.T
            g, i, j = pool.T
            cheap = left[g, i] + right[g, j]
            pool = pool[np.argpartition(-cheap, self.shortlist - 1)[: self.shortlist]]
        scores = np.concatenate(
            [
                np.log1p(t * _scores(a, b, pool[i : i + 1024])).sum(1)
                for i in range(0, len(pool), 1024)
            ]
        )
        winner = scores.argmax()
        self.branch = pool[winner].copy()
        self.gate_score = float(scores[winner] - np.log(len(HYP)))
        self.conditional = self.gate_score > self.product_score
        return self

    def adapt(self, x, y):
        if not hasattr(self, "conditional"):
            raise ValueError("fit source first")
        # Conditional on one prior source estimate. Each regime has a proper prior.
        ll = likelihood(x, y, np.arange(len(BANK)), self.noise)
        prior = np.full_like(ll, 0.25 / ll.size)
        if self.conditional:
            a, b = _parts(x)
            self.edits = _branch_edits(self.branch)
            scores = np.log1p(
                (1 - 2 * self.noise) * np.asarray(y) * _scores(a, b, self.edits)
            ).sum(1)
            weights = np.full(len(scores), 0.60 / (len(scores) - 1))
            weights[0] = 0.15
        else:
            prior[self.old, self.sign] += 0.30
            ids = NEIGHBORS[self.old]
            prior[ids] += 0.45 / (2 * len(ids))
            scores = weights = np.empty(0)
        log = np.r_[(ll + np.log(prior)).ravel(), scores + np.log(weights)]
        u = np.exp(log - log.max())
        u /= u.sum()
        self.post = u[: ll.size].reshape(ll.shape)
        self.gated = u[ll.size :]
        return self

    def predict_proba(self, x):
        p = _contract(x, np.arange(len(BANK)), self.post[:, 0] - self.post[:, 1])
        if self.conditional:
            a, b = _parts(x)
            p += self.gated @ _scores(a, b, self.edits)
        return np.clip(0.5 + 0.5 * p, 0, 1)

    def predict(self, x):
        return np.where(self.predict_proba(x) >= 0.5, 1, -1)
