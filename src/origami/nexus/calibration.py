"""Bind a terminal isolation pass to the exact parent and every earlier gate."""

from dataclasses import asdict
from .experience import bounded, compile_experience, digest, key, prepare
from .isolation import isolate


def calibrate(learner, evidence):
    if learner._frozen or learner._weights is None or learner._isolation is not None:
        raise ValueError("Need an unisolated learned receiver")
    if len(learner._events) >= learner.budget.max_lessons:
        raise ValueError("Lesson limit reached")
    past = [p for p in learner._past if p.role in ("protect", "check")]
    limit = min(
        learner.budget.reads // 2,
        min(256, 4_194_304 // len(learner._weights)) - len(past),
    )
    if limit <= 0:
        raise ValueError("No remaining calibration capacity")
    raw = bounded(evidence, limit)
    if any(
        not isinstance(g, dict) or g.get("role") != "repair" or "cases" not in g
        for g in raw
    ):
        raise ValueError("Supply explicit repair pairs, never tests")
    rows = compile_experience([dict(g, role="dev") for g in raw])
    prompts = {key(c["prompt"]) for g in rows for c in g["cases"]}
    groups = {key(g["group"]) for g in rows}
    if learner._exposure.keys & (prompts | groups) or prompts & groups:
        raise ValueError("Repair overlaps prior evidence")
    learner._expose("repair", groups | prompts)
    pairs = prepare(rows, learner.read, learner.verify)
    policy, summary = isolate(pairs + past, learner._weights)
    records = [dict(g, role="repair") for g in rows]
    if not summary["resolved"] or not summary["opportunities"]:
        # Do not mutate the receiver or allow this failed attempt to become a test.
        return dict(
            decision="abstain",
            reason="unresolved" if not summary["resolved"] else "no_benefit",
            reads=2 * len(rows),
            evidence=summary,
        )
    receipt = dict(
        decision="isolate",
        reads=2 * len(rows),
        prior_pairs=len(past),
        parent=learner._events[-1]["id"],
        weights=digest(learner._weights.tolist()),
        policy=digest(asdict(policy)),
        source=digest(records),
        evidence=summary,
    )
    learner._history.append((learner._weights, len(learner._past)))
    learner._events.append(dict(rows=records, receipt=receipt, id=digest(receipt)))
    learner._anchors = pairs + past
    learner._isolation = policy
    learner._audit = None
    return learner.history[-1]
