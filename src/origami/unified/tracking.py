"""Repeated observations on the same paired development requests, never on the audit."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean

from .qualification import _require
from .windows import Capture


@dataclass(frozen=True)
class CapabilityTracking:
    """Measure two opposing answers in two presentations for each skill.

    Development rows must be grouped as A, B, A', B'. The loss controls use
    exactly the same observations, training schedule and candidate states.
    """

    selector: str = "relational"
    max_examples: int = 4096

    def __post_init__(self):
        if self.selector not in (
            "relational",
            "validation_loss",
            "training_loss",
            "accuracy",
        ):
            raise ValueError("Unknown capability selector")
        if type(self.max_examples) is not int or not 1 <= self.max_examples <= 65536:
            raise ValueError("Tracking requires a budget of 1–65536 example reads")


def validate(panel, checks, cfg, steps, epochs):
    """Bound work up front. Repeated presentations need aligned answers."""
    size = sum(map(len, panel.values()))
    if steps < 2 or size * (1 + epochs * (steps - 1)) > cfg.max_examples:
        raise ValueError("Need two steps per epoch and sufficient tracking budget")
    for key, rows in panel.items():
        if not rows or len(rows) % 4:
            raise ValueError("Tracking needs complete four-request families")
        check = checks[key]
        for i in range(0, len(rows), 4):
            for a, b in zip(rows[i : i + 2], rows[i + 2 : i + 4], strict=True):
                x, y = a["answer"], b["answer"]
                if check(x, y) is not True or check(y, x) is not True:
                    raise ValueError("Align development answers as A, B, A, B")


def _read(net, rows):
    """Minimum signed gap against every other token and mean CE per answer."""
    if net.backend == "mlx":
        import mlx.core as mx
        import mlx.nn as nn

        z, y = net._forward(rows)
        z = z.astype(mx.float32)
        good = mx.maximum(y, 0)
        target = mx.take_along_axis(z, good[..., None], axis=-1)[..., 0]
        other = mx.max(
            mx.where(mx.arange(z.shape[-1]) == good[..., None], -mx.inf, z), axis=-1
        )
        gaps = mx.min(mx.where(y != -100, target - other, mx.inf), axis=1)
        ce = mx.where(y != -100, nn.losses.cross_entropy(z, good), 0).sum(1) / (
            y != -100
        ).sum(1)
        return mx.stack((gaps, ce), axis=1).tolist()
    import torch

    with torch.no_grad():
        z, y = net._forward(rows)
        z = z.float()
        ids = y.clamp_min(0).unsqueeze(-1)
        target = z.gather(-1, ids).squeeze(-1)
        other = z.scatter(-1, ids, float("-inf")).amax(-1)
        gaps = (target - other).masked_fill(y == -100, float("inf")).amin(1)
        ce = torch.nn.functional.cross_entropy(z.transpose(1, 2), y, reduction="none")
        ce = ce.sum(1) / (y != -100).sum(1)
        return torch.stack((gaps, ce), dim=1).cpu().tolist()


def measure(net, bank, check):
    """Pack similar lengths together, then restore the original row identities."""
    start = dict(net.work)
    jobs = sorted(
        (
            (len(row[1]), len(row[0]), k, i, row)
            for k in bank
            for i, row in enumerate(bank[k])
        ),
        key=lambda r: r[:4],
    )
    result = {k: [None] * len(rows) for k, rows in bank.items()}
    vocab = net.vocab_size if net.backend == "mlx" else net.net.config.vocab_size
    i = 0
    while i < len(jobs):
        end = i + 1
        while end < min(i + 16, len(jobs)):
            n = end - i + 1
            if (
                n * jobs[end][0] * vocab > 32000000
                or n * max(r[0] + r[1] for r in jobs[i : end + 1]) > 16384
            ):
                break
            end += 1
        check()
        batch = jobs[i:end]
        values = _read(net, [r[-1] for r in batch])
        for (_, _, k, j, _), pair in zip(batch, values, strict=True):
            result[k][j] = pair
        i = end
    check()
    return dict(
        values=result,
        **{k: net.work[k] - start[k] for k in ("fit_positions", "vocab_rows")},
    )


def _checked(sample, sizes):
    v = sample["values"]
    _require(set(v) == set(sizes), "tracking skills")
    for k, n in sizes.items():
        _require(len(v[k]) == n and n and n % 4 == 0, "tracking rows")
        for item in v[k]:
            _require(
                len(item) == 2
                and all(type(x) in (float, int) and math.isfinite(x) for x in item)
                and item[1] >= 0,
                "tracking values",
            )
    for key in ("fit_positions", "vocab_rows"):
        _require(
            type(sample[key]) is int and sample[key] >= sum(sizes.values()),
            "tracking work",
        )
    return v


def assess(reference, current, old, training_loss):
    """Relate an old answer to itself over time and opposite answers across views."""
    sizes = {k: len(rows) for k, rows in reference["values"].items()}
    base = _checked(reference, sizes)
    now = _checked(current, sizes)
    _require(old and set(old) < set(now), "tracking requires old and new skills")
    losses = protected = hits = total = families = 0
    new = []
    reserve = []
    compact = {}
    checked = {
        (t["skill"], t["index"]): t["change"] in ("retained", "equivalent", "gained")
        for t in current.get("queries", [])
    }
    for k in sorted(now):
        z = [p[0] for p in now[k]]
        margins = [min(z[i : i + 4]) for i in range(0, len(z), 4)]
        passed = [checked.get((k, i), g > 0) for i, g in enumerate(z)]
        complete = sum(all(passed[i : i + 4]) for i in range(0, len(z), 4))
        families += complete
        hits += sum(passed)
        total += len(z)
        if k in old:
            for i, ((before, _), after) in enumerate(zip(base[k], z, strict=True)):
                was = (
                    reference["accepted"][k][i]
                    if "accepted" in reference
                    else before > 0
                )
                if was:
                    protected += 1
                    losses += int(not passed[i])
                    # Do not reward driving an already-safe margin to infinity.
                    reserve.append(
                        min(1.0, max(0.0, after) / min(2.0, before))
                        if passed[i] and before > 0
                        else 0.0
                    )
        else:
            new.append(complete / len(margins))
        compact[k] = fmean(math.tanh(v / 2) for v in margins)
    return dict(
        old_lost=losses,
        old_tracked=protected,
        complete=families,
        hits=hits,
        total=total,
        weakest_new=min(new),
        reserve=fmean(reserve) if reserve else 0.0,
        weakest=min(compact.values()),
        support=fmean(compact.values()),
        validation_loss=fmean(x[1] for k in sorted(now) for x in now[k]),
        training_loss=training_loss,
    )


def priority(selector, row):
    if selector == "training_loss":
        return (-row["training_loss"],)
    if selector in ("validation_loss", "global_validation_loss"):
        return (-row["validation_loss"],)
    if selector == "accuracy":
        return (row["hits"], -row["validation_loss"])
    if selector not in ("relational", "receiver"):
        raise ValueError("Unknown tracking rule")
    return (
        -row["old_lost"],
        row["weakest_new"],
        row["complete"],
        row["hits"],
        row["reserve"],
        row["weakest"],
        row["support"],
        -row["validation_loss"],
    )


class Tracker(Capture):
    """Track each pre-update candidate on the same receiver questions."""

    def __init__(self, cfg, old, offset, bank, reference, check, verify_sample=None):
        super().__init__(cfg, old, offset)
        self.bank, self.reference, self.check = bank, reference, check
        self.samples = []
        self.verify_sample = verify_sample

    def before(self, net, index):
        if index > 1:
            sample = measure(net, self.bank, self.check)
            if self.verify_sample:
                self.verify_sample(sample)
            self.samples.append(sample)
        return super().before(net, index)

    def offer(self, probes):
        row = assess(
            self.reference, self.samples[-1], self.old, self.readings[-1]["loss"]
        )
        return len(self.readings), self.cfg.selector, priority(self.cfg.selector, row)

    def choose(self, net):
        end, window = super().choose(net)
        window["samples"] = self.samples
        window["reference"] = self.reference
        window["local"] = self.winner[0]
        return end, window


def score_epoch(epoch, old, selector):
    w = epoch["window"]
    i = w["local"] - 1
    row = assess(w["reference"], w["samples"][i], old, w["readings"][i]["loss"])
    return priority(selector, row)


def rank_nominee(development_rank, epoch, old, selector):
    """The absolute minimum control collects the panel but never uses it to rerank."""
    prefix = () if selector == "global_validation_loss" else development_rank
    return prefix + score_epoch(epoch, old, selector)


def replay(w, reads, old, selector):
    _require(len(w["samples"]) == len(reads) and reads, "tracking sample count")
    scores = [
        assess(w["reference"], sample, old, r["loss"])
        for sample, r in zip(w["samples"], reads, strict=True)
    ]
    i = max(range(len(scores)), key=lambda j: priority(selector, scores[j]))
    _require(w["local"] == i + 1, "tracking nomination")
    return i + 1, selector


def trajectory(report):
    """Aggregate-only timeline. Includes losers and the cost of fixed probes."""
    cfg = report.get("windows", {})
    if "selector" not in cfg:
        return []
    old = set(report["previous_skills"])
    rows = []
    offset = 0
    trace = report["trace"]
    for epoch in trace["rounds"]:
        w = epoch["window"]
        for i, (sample, r) in enumerate(
            zip(w["samples"], w["readings"], strict=True), 1
        ):
            row = assess(w["reference"], sample, old, r["loss"])
            nomination = i == w["local"]
            actual = epoch["dev"] if nomination else None
            rows.append(
                dict(
                    generated_correct=(
                        sum(x["after"] for x in actual.values()) if actual else None
                    ),
                    generated_old_lost=(
                        sum(v["lost"] for k, v in actual.items() if k in old)
                        if actual
                        else None
                    ),
                    step=offset + i,
                    epoch=epoch["epoch"],
                    nominated=i == w["local"],
                    selected=i == w["local"] and epoch["epoch"] == trace["selected"],
                    **row,
                )
            )
        offset += len(epoch["steps"])
    return rows


def probe_work(report):
    """Forward work inside the fit counters. Never add it twice."""
    total = dict(examples=0, fit_positions=0, vocab_rows=0, observations=0)
    epochs = report["trace"]["rounds"]
    if not epochs or "selector" not in report.get("windows", {}):
        return total
    samples = [epochs[0]["window"]["reference"]]
    for epoch in epochs:
        samples.extend(epoch["window"]["samples"])
    for sample in samples:
        total["observations"] += 1
        total["examples"] += sum(map(len, sample["values"].values()))
        for key in ("fit_positions", "vocab_rows"):
            total[key] += sample[key]
    return total


def calibration(report, development, checkers):
    """Compare repeated probes with real generation on verified nominees only."""
    from .shared import _compare, _exact

    if "selector" not in report.get("windows", {}):
        raise ValueError("No capability tracking on this run")
    trace = report["trace"]
    seen = set()
    result = []
    for epoch in trace["rounds"]:
        if epoch["identifier"] in seen:
            continue
        seen.add(epoch["identifier"])
        w = epoch["window"]
        sample = w["samples"][w["local"] - 1]["values"]
        details = {}
        for name, cases in development.items():
            grade = checkers.get(name, _exact)
            start = _compare(cases, trace["start"][name], grade)
            outputs = epoch["outputs"][name]
            end = _compare(cases, outputs, grade)
            stats = dict(
                answer_misses=0,
                answer_false_alarms=0,
                alternate_correct=0,
                reference_ties=0,
                old_lost=0,
                missed_losses=0,
                false_alerts=0,
            )
            for row, y, (a, _), (b, _), was, now in zip(
                cases,
                outputs,
                w["reference"]["values"][name],
                sample[name],
                start,
                end,
                strict=True,
            ):
                stats["answer_misses"] += int(now and b <= 0)
                stats["answer_false_alarms"] += int(not now and b > 0)
                stats["alternate_correct"] += int(now and b <= 0 and row["answer"] != y)
                if name in report["previous_skills"]:
                    loss = was and not now
                    alert = a > 0 and b <= 0
                    stats["reference_ties"] += int(was and a == 0)
                    stats["old_lost"] += int(loss)
                    stats["missed_losses"] += int(loss and not alert)
                    stats["false_alerts"] += int(alert and not loss)
            details[name] = stats
        result.append(dict(step=w["step"], skills=details))
    return result
