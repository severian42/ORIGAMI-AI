"""Counterfactual residual fit. Each lesson makes at most one gate submission."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Budget:
    rounds: int = 3
    reviews: int = 4
    rehearsal: int = 12
    reads: int = 256
    max_lessons: int = 64
    discovery_reviews: int = 8

    def __post_init__(self):
        for x, maximum in zip(
            vars(self).values(), (8, 32, 128, 4096, 256, 32), strict=True
        ):
            if type(x) != int or not 0 <= x <= maximum:
                raise ValueError("Invalid learning budget")


def batch(pairs):
    if not pairs:
        return None
    return tuple(
        np.stack([getattr(p, k) for p in pairs]) for k in ("x", "base", "sign")
    )


def margins(b, w):
    x, base, y = b
    return (base + x @ w) * y


def report(b, parent, w, *, isolation=None):
    if b is None:
        return dict(pairs=0, correct=0, losses=0, fixes=0, margin=0.0)
    x, base, y = b

    if isolation is None:
        old = margins(b, parent) > 0
        applied = margins(b, w)
    else:
        # Use identical single-row dot products at the qualification boundary.
        rows = x.reshape(-1, len(w))
        previous = np.array([float(h @ parent) for h in rows]).reshape(base.shape)
        old = (base + previous) * y > 0
        change = np.array([float(h @ w) * float(isolation.strength(h)) for h in rows])
        applied = (base + change.reshape(base.shape)) * y
    now = applied > 0
    return dict(
        pairs=int(now.all(1).sum()),
        correct=int(now.sum()),
        losses=int((old & ~now).sum()),
        fixes=int((~old & now).sum()),
        margin=float(np.mean(np.clip(applied, -4, 4))),
    )


def fit(pairs, anchor, contrast):
    x, base, y = batch(pairs)
    t = 4 * y - base
    if contrast:
        x = np.concatenate([x, (x[:, 1:] - x[:, :1])], axis=1)
        t = np.concatenate([t, t[:, 1:] - t[:, :1]], axis=1)
    a = x.reshape(-1, len(anchor))
    if len(a) > 1536:
        raise ValueError("Dual matrix exceeds the bounded fit")
    w = anchor + a.T @ np.linalg.solve(
        a @ a.T + 0.02 * np.eye(len(a)), t.ravel() - a @ anchor
    )
    if not np.isfinite(w).all():
        raise ArithmeticError("Invalid candidate")
    return w * min(1.0, 60 / max(1.0, np.linalg.norm(w))), len(a)


def choose(pool, n, weights, fixed):
    if not n or not pool:
        return []
    if fixed:
        return pool[:n]
    costs = margins(batch(pool), weights).min(1)
    return [pool[i] for i in np.argsort(costs, kind="stable")[:n]]


def transition(parent, past, new, *, budget=Budget(), mode="adaptive", matched=None):
    """One lesson. Past contains only earlier evidence, never the test panel."""
    if mode not in ("adaptive", "fixed", "fresh", "reset", "plain", "full"):
        raise ValueError("Unknown learning policy")
    teach = [p for p in new if p.role == "teach"]
    pending = [p for p in new if p.role == "practice"]
    checked = [p for p in new if p.role == "check"]
    dev = batch([p for p in new if p.role == "dev"])
    if not teach or not checked or dev is None:
        raise ValueError("Need teaching, development and confirmation groups")
    if len(teach) > 128:
        raise ValueError("At most 128 teaching groups")
    old = [p for p in past if p.role in ("teach", "practice")]
    olddev = batch([p for p in past if p.role == "dev"])
    prior = np.zeros_like(parent) if mode in ("fresh", "reset", "full") else parent
    start = report(dev, parent, parent)
    log = dict(
        mode=mode,
        rounds=[],
        solves=0,
        rows=0,
        reviews=0,
        start=start,
        decision="preserve",
        reason="budget",
        gate=None,
    )
    if not budget.rounds:
        return parent, log
    base = teach.copy()
    active = prior
    best = None
    for step in range(budget.rounds):
        if matched is not None:
            schedule = matched["rounds"][step]

            def obtain(pool, ids, limit):
                lookup = {p.group: p for p in pool}
                if len(set(ids)) != len(ids) or len(ids) > limit:
                    raise ValueError("Schedule over budget")
                return [lookup[g] for g in ids]

            reviews = obtain(pending, schedule["practice"], budget.reviews)
            rehearsal = obtain(old, schedule["replay"], budget.rehearsal)
        else:
            reviews = choose(pending, budget.reviews, active, mode in ("fixed", "full"))
            if mode == "full":
                rehearsal = old
            elif mode == "fresh":
                rehearsal = []
            else:
                rehearsal = choose(old, budget.rehearsal, active, mode == "fixed")
        base += reviews
        used = {p.group for p in reviews}
        pending = [p for p in pending if p.group not in used]
        candidate, count = fit(base + rehearsal, prior, mode != "plain")
        log["solves"] += 1
        log["rows"] += count
        log["reviews"] += len(reviews)
        trial = dict(
            practice=[p.group for p in reviews],
            replay=[p.group for p in rehearsal],
            candidates=[],
        )
        log["rounds"].append(trial)
        for rate in (1.0, 0.5, 0.25):
            w = prior + rate * (candidate - prior)
            before = report(olddev, parent, w)
            current = report(dev, parent, w)
            rank = (
                -before["losses"],
                current["pairs"],
                current["correct"],
                current["margin"],
            )
            trial["candidates"].append(dict(scale=rate, old=before, current=current))
            if best is None or rank > best:
                best, active = rank, w
                log.update(selected_round=step + 1, scale=rate)
    # Do not evaluate gates until the single nominee and scale are fixed.
    hold = batch(checked)
    shield = batch([p for p in past if p.role in ("check", "protect")])
    initial = report(hold, parent, parent)
    after = report(hold, parent, active)
    protected = report(shield, parent, active)
    log["gate"] = dict(parent=initial, new=after, old=protected)
    if protected["losses"]:
        reason = "old_loss"
    elif after["correct"] < initial["correct"]:
        reason = "net_loss"
    elif after["pairs"] <= initial["pairs"]:
        reason = "no_pair_gain"
    else:
        log.update(decision="consolidate", reason="verified")
        return active, log
    log.update(decision="revert", reason=reason)
    return parent, log
