"""Bounded, independently verified correction of complementary binary decisions."""

from dataclasses import dataclass, field
from collections.abc import Callable, Mapping
from types import MappingProxyType
from numbers import Real
import random

import numpy as np

from ..learning.generative import encode_rows, divergence

POLICIES = ("relational", "alignment", "uncertainty", "random")
PLANNED = tuple("planned_" + k for k in POLICIES)
STRATEGIES = (
    "inquiry",
    "output",
    "opposition",
    "uncertainty",
    "random",
    "inconsistency",
) + PLANNED


@dataclass(frozen=True)
class DecisionGuide:
    """Active review of an ordered pair of prompts with reversed choice meanings.

    The reviewer returns the first prompt's trusted label or None to defer.
    Opposition scores are probabilities of the first label. LearningPlan
    schedules use fixed priorities. Neither supplies a training label. The existing fit verifier checks BOTH completions.
    """

    review: Callable[[str], str | None] = field(repr=False)
    budget: int
    scores: Mapping[str, float] | None = field(default=None, repr=False)
    strategy: str = "opposition"
    choices: tuple[str, str] = ("A", "B")

    inquiry: object = field(default=None, repr=False)

    def __post_init__(self):
        from .inquiry import Inquiry

        if (self.strategy == "inquiry") != isinstance(self.inquiry, Inquiry) or (
            self.strategy != "inquiry" and self.inquiry is not None
        ):
            raise ValueError("Supply an Inquiry for the inquiry strategy only")
        if (
            not callable(self.review)
            or type(self.budget) is not int
            or not 1 <= self.budget <= 512
        ):
            raise ValueError("Supply a reviewer and a budget of 1–512 pairs per round")
        if self.strategy not in STRATEGIES:
            raise ValueError("Unknown decision strategy")
        if (
            type(self.choices) is not tuple
            or len(self.choices) != 2
            or any(
                not isinstance(v, str)
                or not v
                or v.strip() != v
                or len(v) > 100
                or "\n" in v
                for v in self.choices
            )
            or self.choices[0] == self.choices[1]
        ):
            raise ValueError("Use two distinct single-token choices")
        if self.strategy == "opposition" or self.strategy in PLANNED:
            if not isinstance(self.scores, Mapping) or not 1 <= len(self.scores) <= 512:
                raise ValueError("Supply independent probabilities by pair ID")
            frozen = {}
            for key, v in self.scores.items():
                if (
                    not isinstance(key, str)
                    or not key.strip()
                    or isinstance(v, bool)
                    or not isinstance(v, Real)
                    or not 0 <= v <= 1
                ):
                    raise ValueError("Invalid independent probability")
                frozen[key] = float(v)
            object.__setattr__(self, "scores", MappingProxyType(frozen))
        elif self.scores is not None:
            raise ValueError("Only opposition and planned schedules use scores")

    def _start(self, engine, pair_ids, scaffold):
        cfg = engine.config
        if (
            not pair_ids
            or cfg.candidates
            or cfg.rehearsal not in ("paired", "adaptive")
            or scaffold
            or cfg.selective
        ):
            raise ValueError(
                "Use complementary discovery_pairs, candidates=0 and paired/adaptive rehearsal without scaffolding or selective routing"
            )
        groups = {}
        for i, key in enumerate(pair_ids):
            groups.setdefault(key, []).append(i)
        if any(len(g) != 2 for g in groups.values()):
            raise ValueError("Supply both complementary questions")
        if self.scores is not None and self.scores.keys() != groups.keys():
            raise ValueError("Independent scores and pair IDs must match exactly")
        ids = [engine.tok.encode(c, add_special_tokens=False) for c in self.choices]
        if (
            any(
                len(t) != 1
                or t[0] == engine.tok.eos_token_id
                or engine.tok.decode(t) != c
                for t, c in zip(ids, self.choices)
            )
            or ids[0] == ids[1]
        ):
            raise ValueError(
                "Each choice must round-trip through a single distinct token"
            )
        if self.inquiry is not None:
            if (
                set(self.inquiry.space._keys) != set(groups)
                or not cfg.review_output
                or any(
                    getattr(cfg, k) != v
                    for k, v in self.inquiry.strategy.settings().items()
                )
            ):
                raise ValueError(
                    "Inquiry requires matching probes, recipe and output review"
                )
        return _Review(self, groups, [v[0] for v in ids], cfg.seed)

    def priority(self, key, first, second):
        """Inputs are student probabilities of the first label in each order."""
        if not (0 <= first <= 1 and 0 <= second <= 1):
            raise ValueError("Invalid student probability")
        if self.strategy in PLANNED:
            return self.scores[key]
        if self.strategy in ("uncertainty", "output"):
            return 1 - abs(first - second)
        if self.strategy == "inconsistency":
            return float((first >= 0.5) == (second >= 0.5))
        if self.strategy == "random":
            return 0.0
        p = self.scores[key]
        # Expected fraction of wrong hard choices, mapping the second order back.
        return ((1 - p if first >= 0.5 else p) + (p if second >= 0.5 else 1 - p)) / 2


class _Review:
    def __init__(self, guide, groups, ids, seed):
        self.guide = guide
        self.pending = groups
        self.ids = ids
        self.rng = random.Random(seed)
        self.experiment = guide.inquiry.space.experiment() if guide.inquiry else None

    def collect(self, engine, questions, queries, verify, archive):
        guide = self.guide
        keys = list(self.pending)
        self.rng.shuffle(keys)
        # The same reads in every arm, including random, for matched student work.
        # _score uses the current retained adapter and its actual scope switch.
        probes = [
            (queries[i][0], [tok], None, None)
            for key in keys
            for i in self.pending[key]
            for tok in self.ids
        ]
        trace = dict(
            scored=len(keys),
            reviewed=0,
            deferred=0,
            confirmed=0,
            corrected_pairs=0,
            wrong_choices=0,
        )
        if self.experiment:
            trace["probes"] = []
        inspect = guide.strategy == "output" or getattr(
            getattr(engine, "config", None), "review_output", False
        )
        outputs = {}
        if inspect:
            trace.update(
                decoded=2 * len(keys),
                outside_tokens=0,
                malformed=0,
                wrong_first=0,
                wrong_stopped=0,
            )
        if keys:
            if inspect:
                paths = []
                generated = engine._decode(
                    [queries[i] for key in keys for i in self.pending[key]], paths=paths
                )
                for j, key in enumerate(keys):
                    first = [a[0] for a in paths[2 * j : 2 * j + 2]]
                    stopped = generated[2 * j : 2 * j + 2]
                    invalid = sum(a not in self.ids for a in first)
                    malformed = sum(a not in guide.choices for a in stopped)
                    outputs[key] = (first, stopped, invalid + malformed)
                    trace["outside_tokens"] += invalid
                    trace["malformed"] += malformed
            losses = engine._score(probes)[0].reshape(len(keys), 2, 2)
            if not np.isfinite(losses).all():
                raise FloatingPointError("Nonfinite decision score")
            probs = 1 / (
                1 + np.exp(np.clip(losses[:, :, 0] - losses[:, :, 1], -70, 70))
            )
            by_key = dict(zip(keys, probs))

            def priority(k):
                value = guide.priority(k, *by_key[k])
                if guide.strategy == "output":
                    first, stopped, invalid = outputs[k]
                    return (invalid, int(stopped[0] == stopped[1]), value)
                return (value,)

            if not self.experiment:
                keys.sort(key=priority, reverse=True)
            for _ in range(min(guide.budget, len(keys))):
                if self.experiment:
                    key, item = self.experiment.select(
                        keys, by_key, outputs, guide.inquiry.strategy
                    )
                    item.update(confirmed=False, after=self.experiment.remaining)
                    trace["probes"].append(item)
                    keys.remove(key)
                else:
                    key = keys.pop(0)
                a, b = self.pending.pop(key)
                trace["reviewed"] += 1
                answer = guide.review(key)
                if answer is None:
                    trace["deferred"] += 1
                    continue
                if not isinstance(answer, str) or answer not in guide.choices:
                    raise ValueError("Reviewer must supply a choice or None")
                first = guide.choices.index(answer)
                targets = (first, 1 - first)
                items = [
                    dict(prompt=questions[i], answer=guide.choices[j], pair=key)
                    for i, j in zip((a, b), targets)
                ]
                # Reject the entire transaction on conflicting independent checks.
                if not all(verify(r["prompt"], r["answer"]) is True for r in items):
                    raise ValueError(
                        "Independent verification failed for the reviewed pair"
                    )
                if self.experiment:
                    self.experiment.observe(key, first == 0)
                    item.update(confirmed=True, after=self.experiment.remaining)
                encoded = encode_rows(engine.tok, items, set(), engine.cfg, 2)
                divergence(encoded)
                for i, row in zip((a, b), encoded):
                    if row[0] != queries[i][0]:
                        raise ValueError("Prompt changed during review")
                    archive[i] = (row, False)
                wrong = sum(
                    int((p < 0.5) != target) for p, target in zip(by_key[key], targets)
                )
                if inspect:
                    tokens, stopped, _ = outputs[key]
                    trace["wrong_first"] += sum(
                        t != self.ids[j] for t, j in zip(tokens, targets, strict=True)
                    )
                    trace["wrong_stopped"] += sum(
                        t != guide.choices[j]
                        for t, j in zip(stopped, targets, strict=True)
                    )
                trace["wrong_choices"] += wrong
                trace["corrected_pairs"] += int(wrong > 0)
                trace["confirmed"] += 1
        return trace


def validate_guidance(report, cfg, check, count):
    """Decision counters are additional evidence, never permission to export."""
    if "guidance" not in report:
        check("planning" not in report)
        check(all("review" not in r for r in report["rounds"]))
        return
    g = report["guidance"]
    check(
        g["strategy"] in STRATEGIES and count(g["budget"]) and 1 <= g["budget"] <= 512
    )
    check(
        cfg.candidates == 0
        and cfg.rehearsal in ("paired", "adaptive")
        and not cfg.selective
    )
    from .inquiry import validate_inquiry

    validate_inquiry(report, cfg, check, count)
    remaining = report["questions"] // 2
    check(2 * remaining == report["questions"] and not report["scaffolded"])
    check(("planning" in report) == (g["strategy"] in PLANNED))
    if "planning" in report:
        plan = report["planning"]
        check(count(plan["references"]) and 2 <= plan["references"] <= 64)
        check(
            count(plan["gradients"])
            and plan["gradients"] == remaining + 2 * plan["references"]
        )
        check(
            type(plan["seconds"]) in (int, float)
            and np.isfinite(plan["seconds"])
            and plan["seconds"] >= 0
        )
        check(remaining <= 128 and g["budget"] * cfg.rounds <= min(32, remaining))
        if any(k in plan for k in ("at_risk", "gain", "downside", "score")):
            check(count(plan["at_risk"]) and plan["at_risk"] <= plan["references"])
            check(
                all(
                    type(plan[k]) in (float, int) and np.isfinite(plan[k])
                    for k in ("gain", "downside", "score")
                )
            )
            check(
                plan["downside"] >= 0
                and plan["score"] == plan["gain"] - plan["downside"]
            )
            check((plan["downside"] > 0) == (plan["at_risk"] > 0))
    accepted = 0
    for r in report["rounds"]:
        a = r["review"]
        check(
            all(
                count(a[k])
                for k in (
                    "scored",
                    "reviewed",
                    "confirmed",
                    "corrected_pairs",
                    "deferred",
                    "wrong_choices",
                )
            )
        )
        check(r["search"]["counts"] == {"generated": 0})
        if cfg.review_output or g["strategy"] == "output":
            check(count(a["decoded"]) and a["decoded"] == 2 * remaining)
            check(
                all(
                    count(a[k]) and a[k] <= a["decoded"]
                    for k in ("malformed", "outside_tokens")
                )
            )
            check(
                all(
                    count(a[k]) and a[k] <= 2 * a["confirmed"]
                    for k in ("wrong_first", "wrong_stopped")
                )
            )
        else:
            check(
                not {
                    "decoded",
                    "malformed",
                    "outside_tokens",
                    "wrong_first",
                    "wrong_stopped",
                }.intersection(a)
            )
        check(a["scored"] == remaining and a["reviewed"] == min(remaining, g["budget"]))
        if "planning" in report:
            check(a["deferred"] == 0)
        remaining -= a["reviewed"]
        check(a["deferred"] + a["confirmed"] == a["reviewed"])
        check(a["corrected_pairs"] <= a["confirmed"])
        check(a["corrected_pairs"] <= a["wrong_choices"] <= 2 * a["corrected_pairs"])
        accepted += a["confirmed"]
        check(r["search"]["archive"] == accepted * 2 and r["search"]["frontier"] == 0)
        check(r["training"]["rehearsal"]["eligible_pairs"] == accepted)
        check(r["training"]["rehearsal"]["pairing"] == "declared")
