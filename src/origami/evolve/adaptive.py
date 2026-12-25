"""Bounded model-specific recipe selection from aligned development observations."""

from dataclasses import dataclass
import numpy as np

RULES = ("adaptive", "joint", "mean", "no_margin")
BASE = "preserve"


@dataclass(frozen=True, eq=False)
class StrategyEvidence:
    """Case-aligned correctness and gold-minus-foil logits, layout then order."""

    keys: tuple
    views: tuple
    hits: np.ndarray
    margins: np.ndarray
    protected: np.ndarray

    def __post_init__(self):
        for name in ("keys", "views"):
            labels = getattr(self, name)
            if (
                not isinstance(labels, (list, tuple))
                or not all(isinstance(k, str) and k.strip() for k in labels)
                or len(set(labels)) != len(labels)
                or len(labels) < 2
            ):
                raise ValueError("Need at least two distinct case IDs and layouts")
            object.__setattr__(self, name, tuple(labels))
        for name in ("hits", "margins", "protected"):
            a = np.array(getattr(self, name), copy=True)
            if name == "protected":
                if a.ndim != 1 or not a.size:
                    raise ValueError("Supply protected outcomes in the same order")
            elif a.shape != (len(self.keys), len(self.views), 2):
                raise ValueError("Expected [sources, layouts, two orders]")
            if name == "margins":
                if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
                    raise ValueError("Non-finite or non-numeric evidence")
                a = a.astype(float)
            elif a.dtype.kind != "b":
                raise ValueError("Supply Boolean hits")
            a.setflags(write=False)
            object.__setattr__(self, name, a)

    def _scores(self, rule):
        complete = self.hits.all((1, 2))
        pairs = self.hits.all(2).mean(1)
        acc = self.hits.mean((1, 2))
        minimum = self.margins.min((1, 2))
        strength = 1 / (1 + np.exp(-np.clip(minimum * 0.5, -60, 60)))
        utility = 0.6 * complete + 0.2 * pairs + 0.1 * acc
        if rule == "adaptive":
            utility += 0.1 * strength
        return complete, acc, utility


def select_strategy(base, candidates, *, rule="adaptive"):
    """Compare 1–32 development trials. Never consume test scores. Preserve on ties."""
    if (
        rule not in RULES
        or not isinstance(base, StrategyEvidence)
        or not base.protected.any()
    ):
        raise ValueError("Need a supported rule and a reference with protected hits")
    if (
        not isinstance(candidates, dict)
        or not 1 <= len(candidates) <= 32
        or not all(
            isinstance(k, str) and k.strip() and len(k) <= 128 and k != BASE
            for k in candidates
        )
    ):
        raise ValueError("Use 1–32 named alternatives")
    initial, _, u0 = base._scores(rule)
    leader = (0.0, 0.0)
    winner = BASE
    scores = {}
    for k in [BASE] + sorted(candidates):
        x = base if k == BASE else candidates[k]
        if not isinstance(x, StrategyEvidence) or (
            x.keys,
            x.views,
            x.protected.shape,
        ) != (base.keys, base.views, base.protected.shape):
            raise ValueError(
                "Align development observations before comparing strategies"
            )
        complete, acc, u = x._scores(rule)
        delta = u - u0
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        gain = float(delta.mean()) - 0.5 * se
        lost = int((base.protected & ~x.protected).sum())
        change = int(complete.sum()) - int(initial.sum())
        hits = int(x.hits.sum()) - int(base.hits.sum())
        if rule == "mean":
            rank = (hits, change)
        elif rule == "joint":
            rank = (change, hits)
        else:
            rank = (gain, change)
        reasons = []
        if k != BASE:
            if lost:
                reasons.append("lost protected answers")
            if rule in ("adaptive", "no_margin") and change <= 0:
                reasons.append("no additional complete cases")
            if rank <= (0.0, 0.0):
                reasons.append("no positive advantage")
            if not reasons and rank > leader:
                winner, leader = k, rank
        scores[k] = dict(
            complete=int(complete.sum()),
            accuracy=float(acc.mean()),
            fixed=int((complete & ~initial).sum()),
            broken=int((initial & ~complete).sum()),
            protected=int(x.protected.sum()),
            lost_protected=lost,
            order_effect=float(
                np.abs(x.margins[:, :, 0] - x.margins[:, :, 1]).mean() * 0.5
            ),
            weak_margin=float(x.margins.min((1, 2)).mean()),
            utility_delta=float(delta.mean()),
            stderr=se,
            discounted=gain,
            veto=reasons,
        )
    return dict(
        rule=rule,
        choice=winner,
        cases=len(initial),
        layouts=len(base.views),
        trials=len(candidates),
        scores=scores,
    )
