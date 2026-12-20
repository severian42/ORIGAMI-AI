"""Calibrate once and check independently on a second panel, with an explicit baseline."""

from pathlib import Path
from dataclasses import asdict
import json, time, hashlib
import numpy as np
from .assessment import Policy, paired, recommend, evaluate
from .data import rows, distinct, identity
from .views import readout

DEFAULTS = (
    Policy("full", 2, 1, "native"),
    Policy("bm25", 2, 1),
    Policy("expand", 2, 1),
    Policy("graph", 2, 1),
    Policy("relational", 2, 1),
    Policy("relational", 2, 2, "robust"),
)


def diagnosis(report):
    """Observable errors only. An answer deficit does not identify its internal cause."""
    rotated = report.policy.views > 1
    items = report.items
    wrong = [v for v in items if not v["correct"]]
    changed = [v for v in items if not v["stable"]]
    return dict(
        wrong=len(wrong),
        steady_misses=sum(v["stable"] for v in wrong) if rotated else None,
        unstable=len(changed) if rotated else None,
        rescues_by_rotation=(
            sum(
                v["correct"] and int(np.argmax(v["logits"][0])) != v["target"]
                for v in items
            )
            if rotated
            else None
        ),
        damage_by_rotation=(
            sum(
                not v["correct"] and int(np.argmax(v["logits"][0])) == v["target"]
                for v in items
            )
            if rotated
            else None
        ),
        missing_evidence=sum(not v.get("evidence") for v in wrong),
    )


def decision(model, policy, dataset):
    """Acquire signals first, aligning outcomes only after the last model call."""
    clean = [
        {k: r[k] for k in ("prompt", "choices", "documents", "group", "skill", "id")}
        for r in dataset
    ]
    traces, work = model.measure(clean, policy=policy)
    return evaluate(dataset, traces, work, policy)


class Workflow:
    """Fit a cost-bounded strategy on a pilot and independently audit it. No model updates."""

    def __init__(
        self,
        model,
        *,
        policies=DEFAULTS,
        protect=(),
        max_harm=0.0,
        min_gain=0.0,
        budget=None,
    ):
        self.model = model
        self.policies = tuple(policies)
        if not self.policies or len(set(self.policies)) != len(self.policies):
            raise ValueError("Supply distinct policies with the reference first")
        self.protect = tuple(protect)
        self.max_harm = max_harm
        self.min_gain = min_gain
        self.budget = budget
        self.plan = None
        self.pilot = None

    def _state(self):
        e = self.model.engine
        return dict(
            model=e.kind,
            adapter=e.adapter,
            chat=self.model.use_chat,
            store=hashlib.sha256(
                json.dumps(self.model.memory.documents).encode()
            ).hexdigest(),
        )

    def calibrate(self, dataset):
        self.plan = None
        self.pilot = rows(dataset)
        if any(not r["choices"] for r in self.pilot):
            raise ValueError("Policy calibration requires choice rows")
        self.plan = self.model.predict(
            self.pilot,
            policies=self.policies,
            protect=self.protect,
            max_harm=self.max_harm,
            budget=self.budget,
            min_gain=self.min_gain,
        )
        self.plan.update(
            state=self._state(),
            protect=list(self.protect),
            max_harm=self.max_harm,
            budget=self.budget,
            min_gain=self.min_gain,
        )
        return self.plan

    def check(self, dataset, *, all_policies=False, out=None):
        if self.plan is None or self.plan["chosen"] is None:
            raise ValueError("No feasible calibration")
        if self._state() != self.plan["state"]:
            raise ValueError("Model or memory configuration changed")
        data = rows(dataset)
        distinct(self.pilot, data)
        for part in [self.pilot, data]:
            if any(not r["choices"] for r in part):
                raise ValueError("Expected choice tasks")

        def clusters(x):
            return {r["group"] for r in x if r["group"] != r["id"]}

        if clusters(self.pilot) & clusters(data):
            raise ValueError("Shared group in pilot and check panels")
        selected = Policy(**self.plan["chosen"]["policy"])
        base = self.policies[0]
        if out is not None:
            out = Path(out)
            out.mkdir(parents=True, exist_ok=False)
            (out / "plan.json").write_text(
                json.dumps(self.plan, indent=2, allow_nan=False)
            )
        # Score each unique configuration once. Side comparisons never change the plan.
        order = (
            self.policies if all_policies else tuple(dict.fromkeys([base, selected]))
        )
        reports = {}
        for i, pol in enumerate(order):
            reports[pol] = decision(self.model, pol, data)
            if out:
                reports[pol].save(out / f"check_{i}.json")
        ref = reports[base]
        result = reports[selected]
        matched = self.model.verify(
            ref, result, protect=self.protect, max_harm=self.max_harm
        )
        delta = ref.work["total"] - result.work["total"]
        summary = dict(
            plan=self.plan,
            effect=matched,
            diagnosis=diagnosis(result),
            forecast_error=matched["complete_gain"] - self.plan["chosen"]["forecast"],
            budget_met=self.budget is None
            or result.work["padded"] / len(data) <= self.budget,
            estimated_break_even_queries=(
                int(np.ceil(self.plan["acquisition_seconds"] * len(data) / delta))
                if delta > 0
                else None
            ),
            check={
                p.name: dict(work=r.work, overall=r.overall, skills=r.skills)
                for p, r in reports.items()
            },
        )
        if out:
            (out / "check.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False)
            )
        self.reports = reports
        return summary
