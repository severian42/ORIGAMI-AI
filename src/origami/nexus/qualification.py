"""Separate offline promotion from export authorization."""

import numpy as np
from .experience import bounded, compile_experience, digest, prepare
from .exposure import identities
from .learning import batch, report


def qualify(learner, test):
    if learner._weights is None or learner._frozen or learner._audit is not None:
        raise ValueError("A new candidate may be qualified only once")
    if not learner._exposure.complete:
        raise ValueError("Legacy journal lacks complete exposure history")
    fresh = bounded(test, min(2048, learner.budget.reads // 2))
    if any(g.get("role") != "test" for g in fresh):
        raise ValueError("Require fresh test pairs")
    sizes = None
    if learner._events[-1]["receipt"]["decision"] == "discover_views":
        from .view_session import expand

        old = {g["skill"] for e in learner._events for g in e["rows"]}
        fresh, sizes = expand(fresh, old, learner.budget.reads // 2)
    rows = compile_experience([dict(g, role="check") for g in fresh])
    reserved = identities(rows)
    if not learner._exposure.keys.isdisjoint(reserved):
        raise ValueError("Qualification overlaps history")
    taught = {
        e["receipt"]["skill"]
        for e in learner._events
        if e["receipt"]["decision"] == "consolidate"
    }
    guard = {
        e["receipt"]["skill"]
        for e in learner._events
        if e["receipt"]["decision"] == "protect"
    }
    required = {g["skill"] for e in learner._events for g in e["rows"]}
    groups = {r["skill"] for r in rows}
    if not guard or guard & taught or not required <= groups:
        raise ValueError("Include every skill and separate protected evidence")
    if any(sum(r["skill"] == s for r in rows) < 4 for s in groups):
        raise ValueError("At least four new groups per skill required")
    # A verifier failure or partial model read still consumes the whole panel.
    learner._expose("qualification", reserved)
    pairs = prepare(rows, learner.read, learner.verify)
    zero = np.zeros_like(learner._weights)
    reasons = []
    results = {}
    for name in sorted(groups):
        panel = batch([p for p in pairs if p.skill == name])
        frozen = report(panel, zero, zero)
        final = report(panel, zero, learner._weights, isolation=learner._isolation)
        results[name] = dict(frozen=frozen, candidate=final)
        if learner._isolation is not None:
            versus = report(
                panel, learner._weights, learner._weights, isolation=learner._isolation
            )
            results[name]["versus_full"] = versus
            if versus["losses"]:
                reasons.append([name, "lost_original_success"])
        if learner._prior_isolation is not None:
            previous = report(
                panel, zero, learner._weights, isolation=learner._prior_isolation
            )
            results[name]["prior"] = previous
            x, b, y = panel

            def hits(policy):
                return np.array(
                    [
                        sign
                        * (
                            base
                            + float(h @ learner._weights) * float(policy.strength(h))
                        )
                        > 0
                        for h, base, sign in zip(
                            x.reshape(-1, len(zero)), b.flat, y.flat, strict=True
                        )
                    ]
                )

            losses = int(
                np.sum(hits(learner._prior_isolation) & ~hits(learner._isolation))
            )
            results[name]["prior_losses"] = losses
            if losses:
                reasons.append([name, "lost_isolated_success"])
        if final["losses"]:
            reasons.append([name, "regression"])
        if name in taught and final["pairs"] <= frozen["pairs"]:
            reasons.append([name, "insufficient_transfer"])
    if learner._prior_isolation is not None and not any(
        row["candidate"]["pairs"] > row["prior"]["pairs"] for row in results.values()
    ):
        reasons.append(["discovery", "no_new_pair_gain"])
    views = {}
    if sizes:
        from .view_session import robust_scores

        views = robust_scores(
            pairs, sizes, learner._weights, learner._prior_isolation, learner._isolation
        )
        if not any(r["candidate"] > r["prior"] for r in views.values()):
            reasons.append(["discovery", "no_cross_wording_gain"])
    return dict(
        **(dict(across_views=views, incidents=len(sizes)) if sizes else {}),
        passed=not reasons,
        revision=learner._events[-1]["id"],
        pairs=len(rows),
        panel=digest([rows, sizes]) if sizes else digest(rows),
        reasons=reasons,
        scores=results,
    )
