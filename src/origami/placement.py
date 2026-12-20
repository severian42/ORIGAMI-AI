"""Allocate matched Q/V LoRA ranks under an exact shared parameter constraint."""

from dataclasses import dataclass
import numpy as np
import math


@dataclass(frozen=True)
class RankBudget:
    slots: int = 11
    total: int = 88
    sites: int = 4
    minimum: int = 8
    maximum: int = 32
    quantum: int = 2

    def __post_init__(self):
        if any(
            type(v) != int or v <= 0
            for v in (
                self.slots,
                self.total,
                self.sites,
                self.minimum,
                self.maximum,
                self.quantum,
            )
        ):
            raise ValueError("expected positive integers")
        if (
            self.sites > self.slots
            or not self.minimum * self.sites <= self.total <= self.maximum * self.sites
            or any(v % self.quantum for v in (self.minimum, self.total, self.maximum))
        ):
            raise ValueError("infeasible rank budget")

    def allocate(self, scores, *, flat=False):
        """Maximize sum score[i] log(1+r[i]/4) over exactly sites nonzero ranks."""
        s = np.asarray(scores, float)
        if s.shape != (self.slots,) or not np.isfinite(s).all() or np.any(s < 0):
            raise ValueError("one finite nonnegative score per site required")
        order = np.argsort(-s, kind="stable")[: self.sites]
        r = [0] * self.slots
        for i in order:
            r[i] = self.minimum
        while sum(r) < self.total:
            i = max(
                (j for j in order if r[j] < self.maximum),
                key=lambda j: (
                    (1.0 if flat else s[j]) * math.log1p(self.quantum / (4 + r[j])),
                    -r[j],
                ),
            )
            r[i] += self.quantum
        return tuple(r)

    def parameters(self, ranks, per_rank=6656):
        if (
            len(ranks) != self.slots
            or any(type(r) != int or r < 0 for r in ranks)
            or sum(ranks) != self.total
        ):
            raise ValueError("rank total mismatch")
        return per_rank * self.total


def contrast(kind):
    """Cell order (edit,query) = 00,01,10,11."""
    return (
        np.array(
            {
                "binding": [1, -1, -1, 1],
                "query": [1, -1, 1, -1],
                "edit": [1, 1, -1, -1],
            }[kind],
            np.float32,
        )
        / 4
    )


def pool_scores(energy):
    """Equal weight per pilot world. Input is squared gradient norm per block."""
    a = np.asarray(energy, float)
    if (
        a.ndim != 2
        or not a.size
        or not np.isfinite(a).all()
        or np.any(a < 0)
        or (a.sum(1) <= 0).any()
    ):
        raise ValueError("invalid energies")
    return np.sqrt((a / a.sum(axis=1, keepdims=True)).mean(axis=0))


def specificity(energies, target=0):
    """Score equal-energy normalized Walsh modes by strength times conditional share."""
    e = np.asarray(energies, float)
    if e.ndim != 3 or e.shape[0] != 3 or target not in (0, 1, 2):
        raise ValueError("expected binding, query and edit energies")
    power = np.stack([pool_scores(a) ** 2 for a in e])
    return np.sqrt(power[target]) * power[target] / np.maximum(power.sum(0), 1.0e-30)
