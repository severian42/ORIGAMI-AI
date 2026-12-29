"""Spend a bounded number of free decodes to arbitrate ambiguous token evidence."""

from __future__ import annotations

from dataclasses import dataclass
from .tracking import CapabilityTracking
from .qualification import _require
from ..evolve.episodes import generate


@dataclass(frozen=True)
class ReceiverVerification(CapabilityTracking):
    """Probe fixed development families and resolve likely mistakes with the receiver.

    The loss controls collect identical evidence but ignore it for nomination.
    max_generations bounds additional answers, separate from the fixed probe budget.
    """

    selector: str = "receiver"
    checks_per_step: int = 6
    max_generations: int = 256

    def __post_init__(self):
        if self.selector not in (
            "receiver",
            "validation_loss",
            "training_loss",
            "global_validation_loss",
        ):
            raise ValueError("Unknown receiver selector")
        CapabilityTracking(max_examples=self.max_examples)
        if not (
            type(self.checks_per_step) is int
            and type(self.max_generations) is int
            and 1 <= self.checks_per_step <= self.max_generations <= 65536
        ):
            raise ValueError("Require 1 <= checks_per_step <= max_generations <= 65536")

    def validate_budget(self, panel, steps, epochs):
        if (
            self.checks_per_step > sum(map(len, panel.values()))
            or (steps - 1) * epochs * self.checks_per_step > self.max_generations
        ):
            raise ValueError("Receiver budget exceeds panel or generation limit")


def _accept(check, target, answer):
    if answer is None:
        return False
    if not isinstance(answer, str):
        raise ValueError("Expected text or a missing answer")
    accepted = check(target, answer)
    if type(accepted) is not bool:
        raise ValueError("A receiver must return bool")
    return accepted


def receiver_change(target, before, after, checker):
    """Compare answers against the same task contract. Missing outputs fail closed."""
    was = _accept(checker, target, before)
    now = _accept(checker, target, after)
    return _transition(was, now, before == after)


def _transition(was, now, same):
    if not was:
        return "gained" if now else "unresolved"
    if not now:
        return "forgotten"
    return "retained" if same else "equivalent"


def anchors(dev, checks, start):
    """Protect actual successes, including valid alternative serializations and ties."""
    return {
        k: [
            _accept(checks[k], r["answer"], y)
            for r, y in zip(rows, start[k], strict=True)
        ]
        for k, rows in dev.items()
    }


def select(reference, sample, old, count):
    """Allocate to threatened old answers first, then low-margin old and other rows."""
    jobs = []
    for k, rows in sample["values"].items():
        for i, (gap, _) in enumerate(rows):
            protect = k in old and reference["accepted"][k][i]
            # A failing canonical prefix can be a perfectly valid different string.
            tier = 0 if protect and gap <= 0 else 1 if protect and gap <= 1 else 2
            jobs.append((tier, abs(gap), k, i))
    return [(k, i) for _, _, k, i in sorted(jobs)[:count]]


def _receipt(ids, answers, dev, checks, start):
    rows = []
    for (k, i), answer in zip(ids, answers, strict=True):
        change = receiver_change(dev[k][i]["answer"], start[k][i], answer, checks[k])
        rows.append(dict(skill=k, index=i, output=answer, change=change))
    return rows


def confirm(net, sample, ref, old, cfg, check, dev, checks, start):
    ids = select(ref, sample, old, cfg.checks_per_step)
    work = net.work["decode_positions"]
    token = net.fold.identifier()
    answers = []
    for k, i in ids:
        check()
        answers.extend(generate(net, [dev[k][i]["prompt"]]))
    check()
    if net.fold.identifier() != token:
        raise RuntimeError("Receiver changed candidate weights")
    sample["queries"] = _receipt(ids, answers, dev, checks, start)
    sample["decode_positions"] = net.work["decode_positions"] - work


def replay_checks(cfg, trace, panel, checks, old, budget):
    """Replay grades and query policy. This is not a second execution of the LLM."""
    rounds = trace["rounds"]
    if not rounds:
        return
    cfg.validate_budget(panel, len(rounds[0]["steps"]), len(rounds))
    start = trace["start"]
    actual = anchors(panel, checks, start)
    spent = count = 0
    for e in rounds:
        w = e["window"]
        ref = w["reference"]
        _require(
            ref["accepted"] == actual
            and all(type(x) is bool for v in ref["accepted"].values() for x in v),
            "receiver anchors",
        )
        for sample in w["samples"]:
            ids = select(ref, sample, old, cfg.checks_per_step)
            q = sample["queries"]
            _require(
                isinstance(q, list)
                and len(q) == cfg.checks_per_step
                and all(type(t["index"]) is int for t in q),
                "receiver sample",
            )
            _require(
                q == _receipt(ids, [t["output"] for t in q], panel, checks, start),
                "receiver grades or request order",
            )
            n = sample["decode_positions"]
            _require(type(n) is int and n >= len(q), "receiver cost")
            count += len(q)
            spent += n
        nominated = w["samples"][w["local"] - 1]
        _require(
            all(
                e["outputs"][t["skill"]][t["index"]] == t["output"]
                for t in nominated["queries"]
            ),
            "nominated receiver replay",
        )
    _require(count <= cfg.max_generations and spent <= budget, "receiver budget")


def history(report):
    """Aggregate checks by state. Counts are observations, not independent samples."""
    if "checks_per_step" not in report.get("windows", {}):
        return []
    old = set(report["previous_skills"])
    rows = []
    offset = 0
    for e in report["trace"]["rounds"]:
        w = e["window"]
        for i, s in enumerate(w["samples"], 1):
            counts = dict.fromkeys(
                ("retained", "equivalent", "forgotten", "gained", "unresolved"), 0
            )
            old_lost = rescued = missed = 0
            for t in s["queries"]:
                k, j, c = t["skill"], t["index"], t["change"]
                counts[c] += 1
                if k in old:
                    gap = s["values"][k][j][0]
                    old_lost += int(c == "forgotten")
                    rescued += int(c in ("retained", "equivalent") and gap <= 0)
                    missed += int(c == "forgotten" and gap > 0)
            rows.append(
                dict(
                    step=offset + i,
                    nominated=i == w["local"],
                    selected=i == w["local"]
                    and e["epoch"] == report["trace"]["selected"],
                    checked=len(s["queries"]),
                    decode_positions=s["decode_positions"],
                    old_lost=old_lost,
                    cleared_alerts=rescued,
                    new_alerts=missed,
                    **counts,
                )
            )
        offset += len(e["steps"])
    return rows


def receiver_family(targets, before, after, checker):
    """Audit one A/B/A'/B' family. Require a response to support exactly its side.

    A non-transitive or overly permissive checker can accept the same text for
    two incompatible decisions. Such an output never earns preservation here.
    """
    for rows in (targets, before, after):
        if not isinstance(rows, (list, tuple)) or len(rows) != 4:
            raise ValueError("Provide four aligned requests for each sequence")
    if not all(isinstance(x, str) and x.strip() for x in targets):
        raise ValueError("Expected four nonempty reference answers")
    signatures = ((True, False, True, False), (False, True, False, True))

    def signature(y):
        return tuple(_accept(checker, target, y) for target in targets)

    if any(signature(t) != signatures[i % 2] for i, t in enumerate(targets)):
        raise ValueError(
            "Checker must align the two wordings and distinguish both sides"
        )
    a, b = ([signature(y) for y in outputs] for outputs in (before, after))
    prior = [s == signatures[i % 2] for i, s in enumerate(a)]
    current = [s == signatures[i % 2] for i, s in enumerate(b)]
    changes = [
        _transition(was, now, before[i] == after[i])
        for i, (was, now) in enumerate(zip(prior, current, strict=True))
    ]
    return dict(
        changes=changes,
        complete_before=all(prior),
        complete_after=all(current),
        lost=changes.count("forgotten"),
        gained=changes.count("gained"),
        reversed=[i for i, s in enumerate(b) if s == signatures[1 - i % 2]],
        ambiguous=[i for i, s in enumerate(b) if any(s[::2]) and any(s[1::2])],
    )
