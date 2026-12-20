"""Paired task effects, measured resource use, counterfactual checks and deployment planning."""

from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
import json, time, math
import numpy as np
from .views import readout
from .data import rows, identity
from ..inverse_capability import feasible_menu


@dataclass(frozen=True)
class Policy:
    method: str = "relational"
    k: int = 3
    views: int = 2
    rule: str = "mean"

    def __post_init__(self):
        if self.method not in (
            "none",
            "full",
            "bm25",
            "graph",
            "expand",
            "relational",
            "broken",
        ):
            raise ValueError("Unknown evidence method")
        if self.rule not in ("mean", "prob", "robust", "native", "shuffled"):
            raise ValueError("Unknown readout")
        if (
            type(self.k) != int
            or self.k <= 0
            or type(self.views) != int
            or not 1 <= self.views <= 8
        ):
            raise ValueError("Invalid depth or view count")

    @property
    def name(self):
        return f"{self.method}/{self.k}/{self.views}/{self.rule}"


def grouped(values, keys):
    groups = defaultdict(list)
    for k, v in zip(keys, values, strict=True):
        groups[k].append(v)
    return groups


def summarize(items):
    if not items:
        raise ValueError("No observations")
    groups = grouped(items, [i["group"] for i in items])
    same = []
    changes = []
    for g in groups.values():
        for v in g[1:]:
            if g[0]["choices"] != v["choices"]:
                continue
            diff = g[0]["target"] != v["target"]
            (changes if diff else same).append(
                (g[0]["selected"] != v["selected"]) == diff
            )

    def rate(v):
        return float(np.mean(v)) if v else None

    return dict(
        rows=len(items),
        groups=len(groups),
        accuracy=rate([v["correct"] for v in items]),
        complete=rate([all(u["correct"] for u in g) for g in groups.values()]),
        nll=rate([v["nll"] for v in items]),
        stable=rate([v["stable"] for v in items]),
        variation=rate([v["variation"] for v in items]),
        drift=rate([v["drift"] for v in items]),
        preserved=rate(same),
        responsive=rate(changes),
        same_pairs=len(same),
        changed_pairs=len(changes),
    )


class Report:
    def __init__(self, policy, items, work):
        self.policy = policy
        self.items = items
        self.work = work
        self.overall = summarize(items)
        self.skills = {
            k: summarize(g)
            for k, g in grouped(items, [i["skill"] for i in items]).items()
        }

    def as_dict(self):
        return dict(
            policy=asdict(self.policy),
            overall=self.overall,
            skills=self.skills,
            work=self.work,
            items=self.items,
        )

    def save(self, path):
        with Path(path).open("x", encoding="utf8") as f:
            json.dump(self.as_dict(), f, allow_nan=False, indent=2)

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(Policy(**d["policy"]), d["items"], d["work"])

    def show(self):
        print(
            f'{self.policy.name} · {self.work["total"]:.2f}s · {self.work["positions"]:,} input tokens'
        )
        print("Skill               Accuracy   All variants    Stable     NLL")
        for k, v in [*self.skills.items(), ("Overall", self.overall)]:
            print(
                f'{k:<20} {v["accuracy"]:7.1%} {v["complete"]:12.1%} {v["stable"]:10.1%} {v["nll"]:7.3f}'
            )
        print(
            "Stability means unchanged choice after option rotation."
            if self.policy.views > 1
            else "One view only. No rotation check."
        )


def evaluate(examples, traces, work, policy):
    items = []
    start = time.perf_counter()
    for r, v in zip(examples, traces, strict=True):
        if (r["id"], r["group"], r["skill"]) != (v["id"], v["group"], v["skill"]):
            raise ValueError("Misaligned trace")
        p = readout(v, policy.rule)
        pred = int(p.argmax())
        y = r["answer"]
        items.append(
            dict(
                **v,
                identity=identity(r),
                choices=r["choices"],
                selected=pred,
                target=y,
                correct=bool(y == pred),
                probability=float(p[pred]),
                nll=-math.log(max(1e-300, float(p[y]))),
            )
        )
    work = dict(work, total=work["total"] + time.perf_counter() - start)
    return Report(policy, items, work)


def paired(base, candidate, *, samples=10000, seed=30202):
    """Clustered paired bootstrap, one independent unit per group. Retain both directions."""
    values = []
    keys = []
    rescue = []
    damage = []
    for l, r in zip(base.items, candidate.items, strict=True):
        if any(
            l[k] != r[k]
            for k in ("identity", "id", "target", "group", "skill", "choices")
        ):
            raise ValueError("Reports must cover identical ordered cases and labels")
        if l["correct"] != r["correct"]:
            (rescue if r["correct"] else damage).append(l["id"])
        keys.append(l["group"])
        values.append((int(l["correct"]), int(r["correct"])))
    groups = grouped(values, keys)
    d = np.array(
        [int(all(b for a, b in g)) - int(all(a for a, b in g)) for g in groups.values()]
    )
    rng = np.random.default_rng(seed)
    draw = []
    while len(draw) < samples:
        n = min(samples - len(draw), max(1, 1000000 // len(d)))
        draw.extend(d[rng.integers(len(d), size=(n, len(d)))].mean(1))
    return dict(
        gain=candidate.overall["accuracy"] - base.overall["accuracy"],
        complete_gain=float(d.mean()),
        ci95=np.quantile(draw, [0.025, 0.975]).tolist(),
        rescues=rescue,
        damage=damage,
        groups=len(d),
        seconds=candidate.work["total"] - base.work["total"],
        positions=candidate.work["positions"] - base.work["positions"],
    )


def recommend(reports, *, protect=(), max_harm=0.0, budget=None, min_gain=0.0):
    """Empirical forecast from disjoint pilot cases. Cost is measured padded positions per case."""
    if not reports or min(max_harm, min_gain) < 0:
        raise ValueError("Need a reference and nonnegative thresholds")
    base = reports[0]
    if any(k not in base.skills for k in protect):
        raise ValueError("Unknown protected skill")
    stats = []
    for rep in reports:
        pair = paired(base, rep)
        price = rep.work["padded"] / len(rep.items)
        stats.append(
            dict(
                policy=asdict(rep.policy),
                forecast=pair["complete_gain"],
                interval=pair["ci95"],
                harm=max(
                    [0.0]
                    + [
                        base.skills[k]["accuracy"] - rep.skills[k]["accuracy"]
                        for k in protect
                    ]
                ),
                cost=price,
            )
        )
    valid = [
        i
        for i, r in enumerate(stats)
        if r["harm"] <= max_harm
        and (budget is None or r["cost"] <= budget)
        and (i == 0 or r["forecast"] >= min_gain)
    ]
    if not valid:
        return dict(chosen=None, options=stats)
    target = max(stats[i]["forecast"] for i in valid)
    i = feasible_menu(
        [[-stats[j]["forecast"]] for j in valid],
        [stats[j]["cost"] for j in valid],
        [-target],
    )
    return dict(chosen=stats[valid[i]], options=stats)
