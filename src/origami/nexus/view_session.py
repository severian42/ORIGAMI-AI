"""Private, auditable multi-view review and independent cross-wording gates."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import asdict
import numpy as np

from .discovery import measure, preserve
from .experience import clean, key, digest, bounded, binary
from .invariant import Inquiry, geometry, contact


def _views(row, minimum=2):
    if isinstance(row, (str, bytes, dict)):
        raise ValueError("Supply a group of alternative prompt strings")
    strings = tuple(clean(p) for p in bounded(row, 4))
    if len(strings) < minimum:
        raise ValueError("Each incident needs at least two expressions")
    return strings


def discover_views(learner, groups, *, review, limit):
    if (
        learner._frozen
        or not learner._events
        or learner._events[-1]["receipt"]["decision"] != "isolate"
    ):
        raise ValueError("Start with a private isolated receiver")
    if len(learner._events) >= learner.budget.max_lessons:
        raise ValueError("Lesson limit reached")
    if not callable(review):
        raise TypeError("Provide a review callback")
    if limit is None:
        limit = learner.budget.discovery_reviews
    if type(limit) is not int or not 1 <= limit <= learner.budget.discovery_reviews:
        raise ValueError("Exceeds review budget")
    groups = [_views(g) for g in bounded(groups, 256)]
    prompts = [p for g in groups for p in g]
    w = learner._weights
    if (
        len(prompts) > min(learner.budget.reads, 768, 4194304 // len(w))
        or sum(map(len, prompts)) > 500000
    ):
        raise ValueError("View pool exceeds budget")
    hashes = {key(p) for p in prompts}
    known = learner._exposure.keys
    if len(hashes) != len(prompts) or hashes & known:
        raise ValueError("Repeated or previously exposed view")
    prior = learner._isolation
    learner._expose("view_session", hashes)
    bank = measure(prompts, learner.read, w)
    g = geometry(learner._anchors, w, bank, groups, prior)
    active = Inquiry(g)
    for _ in range(limit):
        i = active.choose()
        if i is None:
            break
        answer = review(groups[i])
        if answer is not None:
            if type(answer) is not str or answer not in ("yes", "no"):
                raise ValueError("Review must return yes, no or None")
            other = "yes" if answer == "no" else "no"
            for p in groups[i]:
                if (
                    learner.verify(p, answer) is not True
                    or learner.verify(p, other) is not False
                ):
                    raise ValueError(
                        "An expression changed truth or failed verification"
                    )
        active.observe(i, answer)
    details = dict(
        reads=len(prompts),
        groups=len(groups),
        eligible=len(g.units),
        limit=limit,
        reviews=len(active.trace),
        verified=len(active.labels),
        checked_views=sum(len(groups[i]) for i in active.labels),
        trace=active.trace,
    )
    if not active.labels:
        return dict(decision="abstain", reason="no_verified_switch", **details)
    policy, solver = g.solution(active.labels)
    if policy is None:
        return dict(decision="abstain", reason=solver["reason"], **details)
    audit = preserve(learner._anchors, w, policy, prior)
    audit.update(contact(bank, g, active.labels, policy))
    if audit["losses"] or audit["max_drift"] > 1e-7 or audit["avoidable_losses"]:
        return dict(
            decision="abstain", reason="interference", protection=audit, **details
        )
    if policy == prior:
        return dict(
            decision="abstain", reason="already_satisfied", protection=audit, **details
        )
    receipt = dict(
        decision="discover_views",
        **details,
        solver=solver,
        protection=audit,
        parent=learner._events[-1]["id"],
        source=digest(groups),
        policy=digest(asdict(policy)),
        weights=digest(w.tolist()),
    )
    learner._history.append((w, len(learner._past)))
    learner._events.append(
        dict(
            rows=[],
            pool=prompts,
            sizes=list(map(len, groups)),
            receipt=receipt,
            id=digest(receipt),
        )
    )
    learner._prior_isolation = prior
    learner._isolation = policy
    learner._audit = None
    return learner.history[-1]


def replay_views(learner, event):
    pool = event["pool"]
    sizes = event["sizes"]
    if (
        not 1 <= len(sizes) <= 256
        or any(type(n) is not int or not 2 <= n <= 4 for n in sizes)
        or sum(sizes) != len(pool)
    ):
        raise ValueError("Invalid view boundaries")
    groups = []
    start = 0
    for n in sizes:
        groups.append(tuple(pool[start : start + n]))
        start += n
    trace = iter(event["receipt"]["trace"])

    def review(group):
        row = next(trace, None)
        if (
            row is None
            or not 0 <= row["index"] < len(groups)
            or groups[row["index"]] != group
        ):
            raise ValueError("Review path differs")
        return row["outcome"]

    return learner.discover_views(
        groups, review=review, limit=event["receipt"]["limit"]
    )


def expand(test, valid_old, cap):
    """Keep verification and the unit of success at the incident level."""
    flat = []
    sizes = []
    counts = Counter()
    for g in test:
        skill = clean(g["skill"])
        counts[skill] += 1
        name = clean(g["group"])
        cases = bounded(g["cases"], 2)
        if len(cases) != 2 or any("views" not in c or "prompt" in c for c in cases):
            raise ValueError("Use cases with views for a cross-wording test")
        variants = [_views(c["views"], 1 if skill in valid_old else 2) for c in cases]
        if len(variants[0]) != len(variants[1]):
            raise ValueError("Align the two cases by wording")
        sizes.append(len(variants[0]))
        for j, both in enumerate(zip(*variants, strict=True)):
            gid = name if not j else digest(["view", name, j])
            flat.append(
                dict(
                    skill=skill,
                    group=gid,
                    role="test",
                    cases=[
                        dict(prompt=p, answer=binary(c["answer"]))
                        for p, c in zip(both, cases, strict=True)
                    ],
                )
            )
    if len(flat) > cap:
        raise ValueError("Expanded test exceeds read budget")
    if min(counts.values()) < 4 or sum(n > 1 for n in sizes) < 4:
        raise ValueError(
            "Need four independent pairs per skill and four multi-view pairs"
        )
    return flat, sizes


def robust_scores(pairs, sizes, w, prior, current):
    scores = defaultdict(Counter)
    start = 0
    for n in sizes:
        bundle = pairs[start : start + n]
        start += n
        if n < 2:
            continue
        row = scores[bundle[0].skill]
        row["incidents"] += 1
        frozen, full = [], []
        for pair in bundle:
            frozen.append(pair.base * pair.sign > 0)
            full.append(
                (pair.base + np.array([float(h @ w) for h in pair.x])) * pair.sign > 0
            )
        f, r = np.asarray(frozen), np.asarray(full)
        row["unreachable"] += int(not (f | r).all())
        # Same label, but each endpoint is uniquely correct in a different view.
        row["opposite_actions"] += int(np.sum((f & ~r).any(0) & (r & ~f).any(0)))
        hits = {}
        for title, policy in (("prior", prior), ("candidate", current)):
            complete = all(
                y * (b + float(h @ w) * float(policy.strength(h))) > 0
                for p in bundle
                for h, b, y in zip(p.x, p.base, p.sign, strict=True)
            )
            row[title] += int(complete)
            hits[title] = complete
        row["fixed"] += int(hits["candidate"] and not hits["prior"])
        row["lost"] += int(hits["prior"] and not hits["candidate"])
    if start != len(pairs):
        raise ValueError("View counts changed")
    return {s: dict(values) for s, values in scores.items()}
