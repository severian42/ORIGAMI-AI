"""Fit a constrained combination on disagreements. No oracle task label at use."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .engram_memory import Memory, solve, targets, rank, authorize
from .engram import _finite

# Each policy sees the same two experts and identical old-answer checks.
MODES = {
    "memory": ("memory",),
    "lora": ("lora",),
    "average": ("average",),
    "global": ("global",),
    "local": ("local",),
    "shuffled": ("shuffled",),
    "choose": ("memory", "lora"),
    "static": ("memory", "lora", "average", "global"),
    "adaptive": ("memory", "lora", "average", "global", "local"),
}


def scale(z):
    return max(float(np.quantile(abs(z), 0.75)), 0.0001)


def normalized(z, s):
    return np.tanh(z / s)


def gates(kernel, m, l):
    """Penalized least squares on individual margins and paired contrasts."""
    y = targets(len(l))
    d = m - l
    # Global prior pulls weakly toward averaging. The correction is kernel ridge.
    pairs = lambda x: x[::2] - x[1::2]

    def prod(x, v):
        return x @ v + pairs(x) @ pairs(v)

    w = float(np.clip((prod(d, y - l) + 0.5) / (1 + prod(d, d)), 0.0, 1.0))
    a = solve(kernel * np.outer(d, d) / 6, y - l - w * d, True)
    return w, d * a / 6


@dataclass
class Outputs:
    mem: np.ndarray
    lora: np.ndarray
    novelty: np.ndarray
    local: np.ndarray
    sham: np.ndarray
    weight: float

    def choose(self, k):
        w = {
            "memory": 1.0,
            "lora": 0.0,
            "global": self.weight,
            "average": 0.5,
            "local": self.local,
            "shuffled": self.sham,
        }[k]
        w = np.broadcast_to(w, self.lora.shape)
        return _finite(self.lora * (1 - w) + self.mem * w), w


class Expert:
    """One consolidation attempt. State for earlier attempts is immutable."""

    def __init__(self, train, cal, z, weights, old, old_cal, seed):
        self.weights = weights
        self.memory = Memory(train, "joint")
        self.cal = Memory(cal, "joint")
        self.old = old
        cr = self.memory.kernel(cal)[0]
        self.ms = scale(cr @ self.memory.alpha)
        self.ls = scale(z)
        m = normalized(cr @ self.memory.alpha, self.ms)
        l = normalized(z, self.ls)
        self.w, self.beta = gates(self.cal.kernel(cal)[0], m, l)
        self.shuffle = np.random.default_rng(seed).permutation(len(cal))
        self.thresholds = [None]
        if old:
            region = np.ones(len(train))
            region[:old] = -1
            self.region = solve(self.memory.kernel(train)[0], region, False)
            # An optional boundary learned entirely from old calibration requests.
            observed = cr[:old_cal] @ self.region
            self.thresholds.extend(sorted(set([0.0, max(0.0, float(observed.max()))])))
        else:
            self.region = None

    def output(self, query, z):
        cross = self.memory.kernel(query)[0]
        cal = self.cal.kernel(query)[0]
        m = normalized(cross @ self.memory.alpha, self.ms)
        l = normalized(z, self.ls)
        novel = cross @ self.region if self.old else np.ones(len(query))
        local = np.clip(self.w + cal @ self.beta, 0.0, 1.0)
        sham = np.clip(self.w + cal[:, self.shuffle] @ self.beta, 0.0, 1.0)
        return Outputs(m, l, novel, local, sham, self.w)


@dataclass(frozen=True)
class Route:
    index: int
    choice: str
    threshold: float | None

    def mix(self, out, prior):
        proposal, w = out.choose(self.choice)
        update = (
            np.ones(len(w), bool)
            if self.threshold is None
            else out.novelty > self.threshold
        )
        return np.where(update, proposal, prior), w, update

    def record(self):
        return dict(index=self.index, choice=self.choice, threshold=self.threshold)


def promote(index, policy, thresholds, out, prior, old):
    proposals = []
    best = None
    for k in MODES[policy]:
        for threshold in thresholds:
            trial = Route(index, k, threshold)
            z, w, update = trial.mix(out, prior)
            event = authorize(prior, z, old)
            proposals.append(dict(**trial.record(), **event, updated=int(update.sum())))
            if not event["accepted"]:
                continue
            # Rank on paired protection outcomes. Prefer a simple commit when tied.
            order = (*rank(z, old)[:2], int(threshold is None), rank(z, old)[2])
            if best is None or order > best[0]:
                best = (order, trial, z)
    return (None, prior, proposals) if best is None else (*best[1:], proposals)
