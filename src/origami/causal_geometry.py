"""Local, opt-in response measurements for finite associative tasks.

Input consists solely of training products, probe operands, and model replies.
Class relabeling of all operands and logit columns together preserves the profile.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Witnesses:
    edges: np.ndarray
    labels: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_products(cls, train, probes):
        """Derive probe equality edges and one-step anchored associativity proofs."""
        table = {(int(a), int(b)): int(c) for a, b, c in train}
        query = {tuple(map(int, pair)): i for i, pair in enumerate(probes)}
        if (
            len(table) != len(train)
            or len(query) != len(probes)
            or table.keys() & query.keys()
        ):
            raise ValueError("expected disjoint, unique operand pairs")
        right = {}
        for (b, c), bc in table.items():
            right.setdefault(b, []).append((c, bc))
        edges = set()
        labels = np.full(len(probes), -1, dtype=int)
        counts = np.zeros(len(probes), dtype=int)
        for (a, b), ab in table.items():
            for c, bc in right.get(b, ()):
                x, y = (ab, c), (a, bc)
                if x == y:
                    continue
                if x in query and y in query:
                    edges.add(tuple(sorted((query[x], query[y]))))
                for u, v in ((x, y), (y, x)):
                    if u in query and v in table:
                        i, target = query[u], table[v]
                        if labels[i] not in (-1, target):
                            raise ValueError("conflicting associativity witnesses")
                        labels[i] = target
                        counts[i] += 1
        return cls(np.asarray(sorted(edges), int).reshape(-1, 2), labels, counts)


def probabilities(z):
    z = np.asarray(z, dtype=float)
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _cosine(x, y):
    scale = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.sum(x * y, axis=-1) / np.maximum(scale, 1e-12)


def _responses(z, p, w):
    """Return anchored scores followed by label-free relation scores."""
    ids = np.flatnonzero(w.labels >= 0)
    if not len(ids) or not len(w.edges):
        raise ValueError("need both anchored and unanchored witnesses")
    labels = w.labels[ids]
    logit = z[:, ids, labels]
    rival = z[:, ids].copy()
    rival[:, np.arange(len(ids)), labels] = -np.inf
    margin = logit - rival.max(-1)
    hit = z.argmax(-1)
    prob = p[:, ids, labels]
    a, b = w.edges.T
    dot = (p[:, a] * p[:, b]).sum(-1)
    centered = z - z.mean(1, keepdims=True)
    return np.stack(
        [
            (hit[:, ids] == labels).mean(1),
            prob.mean(1),
            margin.mean(1),
            np.maximum(-margin, 0).mean(1),
            np.minimum(margin, 0).std(1),
            np.log(prob.clip(1e-50)).mean(1),
            (hit[:, a] == hit[:, b]).mean(1),
            dot.mean(1),
            _cosine(centered[:, a], centered[:, b]).mean(1),
            np.abs(p[:, a] - p[:, b]).sum(-1).mean(1),
        ],
        axis=-1,
    )


def profile(logits, w):
    """Simultaneous matched and cyclic null views with identical marginal replies."""
    z = np.asarray(logits, dtype=float)
    if z.ndim != 3 or z.shape[1] != len(w.labels) or not np.isfinite(z).all():
        raise ValueError("expected finite snapshots by probes by classes")
    p = probabilities(z)
    direct = _responses(z, p, w)
    null = np.mean(
        [_responses(np.roll(z, k, 1), np.roll(p, k, 1), w) for k in (7, 17, 39, 51)],
        axis=0,
    )
    return direct, null


def coordinates(direct, null, basis):
    """The raw and excess bases are invertible with the retained null block."""
    if basis == "anchor":
        return direct[..., :6]
    if basis == "agreement":
        return np.concatenate([(direct - null)[..., 6:], null[..., 6:]], axis=-1)
    if basis == "raw":
        return np.concatenate([direct, null], axis=-1)
    if basis == "orig":
        return np.concatenate([direct - null, null], axis=-1)
    raise ValueError("unknown relation basis")


def temporal(x, history, before, release, keep, preview):
    """Preserve main responses, history and the two-way action contrast."""
    now = x[before]
    pieces = [now, now - x[history]]
    if preview:
        pieces.extend([x[keep] - now, x[release] - x[keep]])
    return np.concatenate(pieces, axis=-1)


@dataclass(frozen=True)
class ResponseModel:
    """One intervention and one measured receiver, with explicit abstention."""

    estimator: object
    deadband: float = 0.0

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("expected a finite feature matrix")
        return self.estimator.predict(x)

    def actions(self, features):
        if not np.isfinite(self.deadband) or self.deadband < 0:
            raise ValueError("invalid deadband")
        score = self.predict(features)
        return np.where(
            score > self.deadband,
            "release",
            np.where(score < -self.deadband, "sustain", "abstain"),
        )


def transitions(before, release, sustain, w):
    """Paired, per-question repair and damage relative to a common starting point."""
    idx = np.flatnonzero(w.labels >= 0)
    y = w.labels[idx]
    parts = []
    for k in (0, 7, 17, 39, 51):
        z = np.roll(np.stack([before, release, sustain]), k, axis=1)[:, idx]
        hit = z.argmax(2) == y
        p = probabilities(z)[:, np.arange(len(idx)), y]
        delta = p[1] - p[2]
        move = hit[1].astype(float) - hit[2]
        tied = z[1].argmax(1) == z[2].argmax(1)
        parts.append(
            [
                np.maximum(move, 0).mean(),
                np.maximum(-move, 0).mean(),
                np.maximum(delta, 0).mean(),
                np.maximum(-delta, 0).mean(),
                (delta * hit[0]).mean(),
                (delta * ~hit[0]).mean(),
                (delta * tied).mean(),
                (delta * ~tied).mean(),
            ]
        )
    return np.asarray(parts[0]), np.mean(parts[1:], axis=0)
