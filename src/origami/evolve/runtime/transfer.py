"""Qualification of a learning strategy across matched, independently tested courses."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import numpy as np

from ..job import _key
from .mastery import RelationalMasteryGate


@dataclass(frozen=True)
class LearningOutcome:
    """One tested lesson. Supply independent split IDs and real replay measurements.

    The unit is a whole task in an ordered course. Individual questions and
    paraphrases do not count as independent replications.
    """

    model: str
    order: str
    stage: int
    skill: str
    history: str
    panel: str
    budget: str
    families: int
    solved: int
    wrong: int
    unanswered: int
    acquired: int
    dev_pairs: int
    inherited: bool
    emphasis: bool
    retained: bool

    def __post_init__(self):
        if any(
            not isinstance(x, str) or not x.strip()
            for x in (
                self.model,
                self.order,
                self.skill,
                self.history,
                self.panel,
                self.budget,
            )
        ):
            raise ValueError("Identify every task, receiver, panel and budget")
        integers = (
            self.stage,
            self.families,
            self.solved,
            self.wrong,
            self.unanswered,
            self.acquired,
            self.dev_pairs,
        )
        if (
            any(type(x) is not int or x < 0 for x in integers)
            or self.stage < 1
            or not 1 <= self.families <= 682
            or self.solved > self.families
            or self.acquired > self.dev_pairs
            or self.dev_pairs < 1
            or not self.families - self.solved
            <= self.wrong + self.unanswered
            <= 12 * (self.families - self.solved)
        ):
            raise ValueError("Inconsistent outcome counts")
        if not all(
            type(x) is bool for x in (self.inherited, self.emphasis, self.retained)
        ):
            raise ValueError("Report actual inheritance, adaptive use and retention")

    @classmethod
    def measure(
        cls,
        *,
        model,
        order,
        stage,
        skill,
        history,
        budget,
        rows,
        outputs,
        dev_before,
        dev_after,
        inherited,
        emphasis,
        retained,
    ):
        """Score complete external families and newly correct development pairs.

        dev_before and dev_after are aligned Boolean flags in pair order for
        the same skill before and after training. No improvement is credited
        for a pair already solved at initialization.
        """
        outcome = RelationalMasteryGate().evaluate(rows, outputs)
        if (
            not isinstance(dev_before, (list, tuple))
            or not isinstance(dev_after, (list, tuple))
            or not dev_before
            or len(dev_before) != len(dev_after)
            or len(dev_before) % 2
            or not all(
                type(b) is bool for flags in (dev_before, dev_after) for b in flags
            )
        ):
            raise ValueError(
                "Supply paired development flags before and after training"
            )
        if not isinstance(budget, dict) or not budget:
            raise ValueError("Supply a matched work specification")
        acquired = sum(
            not all(dev_before[i : i + 2]) and all(dev_after[i : i + 2])
            for i in range(0, len(dev_before), 2)
        )
        wrong = sum(
            y is not None and y.strip() != r["answer"].strip()
            for r, y in zip(rows, outputs, strict=True)
        )
        return cls(
            model=model,
            order=order,
            stage=stage,
            skill=skill,
            history=history,
            panel=_key(rows),
            budget=_key(budget),
            families=len(rows) // 12,
            solved=outcome["counts"]["complete"],
            wrong=wrong,
            unanswered=sum(y is None for y in outputs),
            acquired=acquired,
            dev_pairs=len(dev_before) // 2,
            inherited=inherited,
            emphasis=emphasis,
            retained=retained,
        )


def _index(rows):
    result = {}
    for r in rows:
        if not isinstance(r, LearningOutcome):
            raise TypeError("Expected LearningOutcome rows")
        key = r.model, r.order, r.stage
        if key in result:
            raise ValueError("Duplicate receiver, order or lesson")
        result[key] = r
    if not result or len({r.history for r in result.values()}) != 1:
        raise ValueError("One history setting per arm")
    return result


def verify_compounding(
    treatment,
    control,
    *,
    warmup=2,
    minimum_points=5.0,
    seed=9101,
    require_emphasis=False,
):
    """Test an acquisition claim separately from retaining an individual skill.

    Require a complete paired grid and a positive trend across two equally
    sized post-warmup windows. Use a paired skill-cluster bootstrap, keeping
    all models and orders together. This is a study decision, never permission
    to deploy weights. Inputs must be externally verified and uncontaminated.
    """
    if (
        type(warmup) is not int
        or warmup < 0
        or type(seed) is not int
        or seed < 0
        or type(minimum_points) not in (int, float)
        or not 0 < minimum_points <= 100
        or type(require_emphasis) is not bool
    ):
        raise ValueError("Invalid study configuration")
    a, b = _index(treatment), _index(control)
    if (
        a.keys() != b.keys()
        or next(iter(a.values())).history == next(iter(b.values())).history
    ):
        raise ValueError("Compare two distinct histories on the same course grid")
    models = sorted({k[0] for k in a})
    orders = sorted({k[1] for k in a})
    last = max(k[2] for k in a)
    if (
        last - warmup < 4
        or (last - warmup) % 2
        or len(a) != len(models) * len(orders) * last
    ):
        raise ValueError(
            "Use two equal windows, at least two lessons each, on a complete grid"
        )
    for key, row in a.items():
        other = b[key]
        if any(
            getattr(row, f) != getattr(other, f)
            for f in ("skill", "panel", "budget", "families", "dev_pairs")
        ):
            raise ValueError("Unmatched task, panel or budget")
    sequence = None
    for model in models:
        for order in orders:
            names = {a[model, order, j].skill for j in range(1, last + 1)}
            if len(names) != last or (sequence is not None and names != sequence):
                raise ValueError("Each skill must occur once per course")
            sequence = names
    later = sorted(k for k in a if k[2] > warmup)
    mid = (last + warmup) // 2
    early = [k for k in later if k[2] <= mid]
    late = [k for k in later if k[2] > mid]

    def contrast(keys):
        total = sum(a[k].families for k in keys)
        delta = sum(a[k].solved - b[k].solved for k in keys)
        return 100 * delta / total

    by_model = {m: contrast([k for k in later if k[0] == m]) for m in models}
    by_order = {o: contrast([k for k in later if k[1] == o]) for o in orders}
    clusters = Counter()
    denominator = Counter()
    for k in later:
        name = a[k].skill
        clusters[name] += a[k].solved - b[k].solved
        denominator[name] += a[k].families
    names = sorted(clusters)
    if len(names) > 256:
        raise ValueError("Split studies over 256 independent tasks")
    ix = np.random.default_rng(seed).integers(len(names), size=(10000, len(names)))
    effects = np.array([clusters[x] for x in names])[ix].sum(1)
    sizes = np.array([denominator[x] for x in names])[ix].sum(1)
    bounds = np.quantile(100 * effects / sizes, [0.025, 0.975]).tolist()

    def totals(arm):
        return {
            f: sum(getattr(arm[k], f) for k in later)
            for f in (
                "families",
                "solved",
                "wrong",
                "unanswered",
                "acquired",
                "dev_pairs",
                "inherited",
                "emphasis",
            )
        }

    left, right = totals(a), totals(b)
    gates = dict(
        useful=contrast(later) >= minimum_points,
        positive_lower_bound=bounds[0] > 0,
        replicated=all(v > 0 for v in [*by_model.values(), *by_order.values()]),
        growing=contrast(late) > contrast(early),
        no_extra_errors=left["wrong"] <= right["wrong"],
        retained=all(r.retained for r in [*a.values(), *b.values()]),
        repeated_transfer=all(
            sum(int(a[k].inherited) for k in later if k[:2] == (m, o)) >= 2
            for m in models
            for o in orders
        ),
        newly_acquired=left["acquired"] > right["acquired"],
    )
    if require_emphasis:
        gates["adapted"] = all(
            any(a[k].emphasis for k in later if k[:2] == (m, o))
            for m in models
            for o in orders
        )
    return dict(
        passed=all(gates.values()),
        checks=gates,
        treatment=left,
        control=right,
        points=contrast(later),
        interval=bounds,
        clusters=len(names),
        by_model=by_model,
        by_order=by_order,
        early_points=contrast(early),
        late_points=contrast(late),
    )
