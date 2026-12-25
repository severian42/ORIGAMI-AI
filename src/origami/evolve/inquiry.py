"""Active, bounded binary experiments over a finite family of response profiles."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from itertools import islice
import numpy as np

from .evidence import digest_report

FEATURES = ("value", "risk", "uncertainty", "conflict", "novelty")


@dataclass(frozen=True)
class Strategy:
    """Acquisition preferences plus a bounded paired training recipe. No safety knobs."""

    weights: tuple = (0.35, 0.25, 0.15, 0.1, 0.15)
    counterfactual: float = 0.2
    rehearsal: str = "adaptive"

    def __post_init__(self):
        if (
            not isinstance(self.weights, (tuple, list))
            or len(self.weights) != len(FEATURES)
            or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in self.weights)
            or sum(self.weights) <= 0
            or type(self.counterfactual) not in (float, int)
            or not 0 <= self.counterfactual <= 1
            or self.rehearsal not in ("paired", "adaptive")
        ):
            raise ValueError(
                "Require five nonnegative bounded weights and a paired recipe"
            )
        object.__setattr__(self, "weights", tuple(float(v) for v in self.weights))

    def as_dict(self):
        return dict(
            weights=list(self.weights),
            counterfactual=self.counterfactual,
            rehearsal=self.rehearsal,
        )

    def settings(self):
        return dict(counterfactual=self.counterfactual, rehearsal=self.rehearsal)


class ProbeSpace:
    """For each pair ID provide predictions for the first orientation, one per hypothesis.
    Each row is a possible query. The second orientation must reverse the answer.
    True means the first label (A). Neither the answer key nor a fitted model is needed.
    """

    def __init__(self, profiles, *, costs=None, importance=None):
        if not isinstance(profiles, dict) or not 1 <= len(profiles) <= 512:
            raise ValueError("Supply 1–512 probe profiles")
        keys = tuple(profiles)
        if any(not isinstance(k, str) or not k.strip() for k in keys):
            raise ValueError("Supply named profiles")
        rows = [tuple(islice(profiles[k], 129)) for k in keys]
        h = len(rows[0])
        if not 1 <= h <= 128 or any(
            len(row) != h or any(type(v) is not bool for v in row) for row in rows
        ):
            raise ValueError("Expected a rectangular table of 1–128 boolean hypotheses")

        def vector(values, positive):
            if values is None:
                return (1.0,) * len(keys)
            if (
                not isinstance(values, dict)
                or values.keys() != profiles.keys()
                or any(
                    type(x) not in (int, float)
                    or not 0 <= x <= 1e9
                    or (positive and x < 1e-6)
                    for x in values.values()
                )
            ):
                raise ValueError(
                    "Provide bounded importance and positive costs for all probes"
                )
            if not any(values.values()):
                raise ValueError("Need positive total importance")
            return tuple(float(values[k]) for k in keys)

        self._keys = keys
        self._rows = tuple(rows)
        self._costs = vector(costs, True)
        self._mass = vector(importance, False)

    @classmethod
    def from_rules(cls, cases, rules, **options):
        """Compile unlabelled cases using trusted local alternative rules. Never run generated code."""
        rules = tuple(islice(rules, 129))
        if not 1 <= len(cases) <= 512 or not 1 <= len(rules) <= 128:
            raise ValueError("Probe limits exceeded")
        return cls(
            {k: [rule(x) for rule in rules] for k, x in cases.items()}, **options
        )

    def experiment(self):
        """Start an independent query session with a uniform prior over the hypotheses."""
        return Experiment(self)

    def fingerprint(self):
        return digest_report([self._keys, self._rows, self._costs, self._mass])

    def inquiry(self, strategy=Strategy(), *, frozen=False):
        return Inquiry(self, strategy, frozen)


@dataclass(frozen=True)
class Inquiry:
    space: ProbeSpace
    strategy: Strategy
    frozen: bool = False

    def __post_init__(self):
        if (
            not isinstance(self.space, ProbeSpace)
            or not isinstance(self.strategy, Strategy)
            or type(self.frozen) is not bool
        ):
            raise ValueError("Invalid inquiry")

    def describe(self):
        return dict(
            space=self.space.fingerprint(),
            hypotheses=len(self.space._rows[0]),
            strategy=self.strategy.as_dict(),
            frozen=self.frozen,
        )


class Experiment:
    """Finite, noiseless value of information. Observations must come from a trusted check."""

    def __init__(self, space):
        self.space = space
        self.index = MappingProxyType({k: i for i, k in enumerate(space._keys)})
        self._matrix = np.asarray(space._rows, dtype=np.float64)
        self._mass = np.asarray(space._mass, dtype=float)
        self._mass /= self._mass.sum()
        self._alive = np.ones(self._matrix.shape[1], bool)
        self._used = set()

    @property
    def remaining(self):
        """Zero indicates all hypotheses were contradicted, never certainty."""
        return int(self._alive.sum())

    def observe(self, key, answer):
        if type(answer) is not bool or key not in self.index or key in self._used:
            raise ValueError(
                "Only fresh externally confirmed booleans can update a profile"
            )
        self._alive &= self._matrix[self.index[key]] == answer
        self._used.add(key)

    def _gains(self, idx):
        h = self.remaining
        if h < 2:
            return np.zeros(len(idx))
        m = self._matrix[:, self._alive]
        count = m.sum(axis=1)
        q = m[idx]
        one = q.sum(axis=1)[:, None]
        yes = np.einsum("ij,kj->ik", q, m)
        no = count - yes
        # Expected 0/1 Bayes risk before and after each answer, aggregated over paid decisions.
        delta = (
            np.minimum(count, h - count)
            - np.minimum(yes, one - yes)
            - np.minimum(no, h - one - no)
        )
        return np.maximum(0.0, (delta * self._mass).sum(axis=1) / h)

    def values(self):
        """Expected reduction in weighted decision error divided by probe cost."""
        keys = [k for k in self.index if k not in self._used]
        gains = self._gains([self.index[k] for k in keys])
        return {
            k: float(g) / self.space._costs[self.index[k]] for k, g in zip(keys, gains)
        }

    def ask(self):
        """Return the best separating probe, or None if no positive one-step gain remains."""
        values = self.values()
        best = max(values, key=values.get, default=None)
        return best if best and values[best] > 0 else None

    def select(self, keys, probs, outputs, strategy):
        idx = [self.index[k] for k in keys]
        gain = self._gains(idx)
        x = np.asarray([probs[k] for k in keys], dtype=float)
        if (
            x.shape != (len(keys), 2)
            or not np.isfinite(x).all()
            or np.any((x < 0) | (x > 1))
        ):
            raise ValueError("Invalid receiver measurements")
        # Return both orderings to the first prompt's orientation.
        a, b = x[:, 0], 1 - x[:, 1]
        belief = (a + b) * 0.5
        uncertainty = 1 - np.abs(a + b - 1)
        conflict = np.maximum(
            abs(a - b),
            [
                float(outputs[k][2] > 0 or outputs[k][1][0] == outputs[k][1][1])
                for k in keys
            ],
        )
        matrix = self._matrix[idx]
        prior = (
            matrix[:, self._alive].mean(1) if self.remaining else np.full(len(idx), 0.5)
        )
        risk = (
            prior * (1 - belief) + (1 - prior) * belief
            if self.remaining
            else np.zeros(len(idx))
        )
        novelty = np.ones(len(idx))
        for k in sorted(self._used):
            d = (matrix != self._matrix[self.index[k]]).mean(1)
            novelty = np.minimum(novelty, 2 * np.minimum(d, 1 - d))
        signals = np.column_stack((2 * gain, risk, uncertainty, conflict, novelty))
        totals = (signals @ np.asarray(strategy.weights)) / np.asarray(
            self.space._costs
        )[idx]
        best = int(np.argmax(totals))
        i = idx[best]
        return keys[best], dict(
            index=i,
            before=self.remaining,
            cost=self.space._costs[i],
            gain=float(gain[best]),
            signals=signals[best].tolist(),
            score=float(totals[best]),
        )


def validate_inquiry(report, cfg, check, count):
    g = report["guidance"]
    if g["strategy"] != "inquiry":
        check(
            "inquiry" not in g
            and all("probes" not in x["review"] for x in report["rounds"])
        )
        return
    meta = g["inquiry"]
    check(
        type(meta["frozen"]) is bool
        and isinstance(meta["space"], str)
        and len(meta["space"]) == 64
    )
    strategy = Strategy(**meta["strategy"])
    check(
        all(getattr(cfg, k) == v for k, v in strategy.settings().items())
        and cfg.review_output
    )
    live = meta["hypotheses"]
    check(count(live) and 1 <= live <= 128)
    seen = set()
    for row in report["rounds"]:
        r = row["review"]
        check(len(r["probes"]) == r["reviewed"])
        check(sum(x["confirmed"] for x in r["probes"]) == r["confirmed"])
        for x in r["probes"]:
            i = x["index"]
            check(count(i) and i < report["questions"] // 2 and i not in seen)
            seen.add(i)
            check(
                type(x["confirmed"]) is bool
                and x["before"] == live
                and count(x["after"])
                and x["after"] <= live
            )
            check(x["confirmed"] or x["after"] == live)
            check(
                len(x["signals"]) == len(FEATURES)
                and all(0 <= v <= 1 + 1e-12 for v in x["signals"])
            )
            check(1e-6 <= x["cost"] <= 1e9 and x["signals"][0] == 2 * x["gain"])
            check(
                math.isclose(
                    sum(a * b for a, b in zip(x["signals"], strategy.weights))
                    / x["cost"],
                    x["score"],
                    abs_tol=1e-12,
                )
            )
            live = x["after"]
