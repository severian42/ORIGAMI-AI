"""Choose which intervention verdict to buy, then reuse its effect without a lookup."""

from __future__ import annotations
from dataclasses import asdict
import numpy as np
from .experience import key, clean, bounded, feature, digest
from .isolation import Isolation, panel


def design(x):
    return np.column_stack((np.ones(len(x)), x))


def coefficients(policy, width):
    return np.r_[
        policy.offset, policy.direction if policy.direction else np.zeros(width)
    ]


def measure(prompts, read, weights):
    rows = [feature(read(p)) for p in prompts]
    x = np.stack([v[0] for v in rows])
    if x.shape != (len(prompts), len(weights)):
        raise ValueError("Observation width changed")
    b = np.array([s[1] - s[0] for _, s, _ in rows])
    d = x @ weights
    if not np.isfinite(b).all() or not np.isfinite(b + d).all():
        raise ValueError("Invalid scores")
    return x, b, d


def project(x, protected):
    """Row space orthogonal to previously disputed decisions, including the bias."""
    if not len(protected):
        return x.copy()
    _, scale, v = np.linalg.svd(protected, full_matrices=False)
    axes = v[scale > max(1e-12, scale[0] * 1e-11)]
    return x - (x @ axes.T) @ axes


def anchors(records, w):
    x, b, y, d = panel(records, w)
    risk = np.sign(b) != np.sign(b + d)
    return design(x[risk])


def preserve(records, w, policy, reference):
    x, b, y, d = panel(records, w)
    before = reference.strength(x)
    after = policy.strength(x)
    required = (b * y > 0) | ((b + d) * y > 0) | ((b + before * d) * y > 0)
    loss = required & ((b + after * d) * y <= 0)
    disputed = np.sign(b) != np.sign(b + d)
    drift = np.max(np.abs(after[disputed] - before[disputed]), initial=0.0)
    return dict(checked=len(y), losses=int(loss.sum()), max_drift=float(drift))


def _scores(method, eligible, scale, cuts, kernel, width):
    """A column is the effect of fixing one more strength with a unit innovation."""
    ids = np.flatnonzero(eligible)
    var = np.diag(kernel)[ids]
    if method == "uncertainty":
        return -np.abs(scale[ids] - cuts[ids])
    if method == "diversity":
        return var
    sub = kernel[np.ix_(ids, ids)]
    reduce = (sub * sub).sum(0) / var
    if method == "variance":
        return reduce
    if method != "consequence":
        raise ValueError("Unknown acquisition rule")
    # Compare hypothetical preserve and apply constraints. Discount a question's
    # own outcome, which cannot count as a transferable improvement.
    influence = sub / var
    margin = scale[ids] - cuts[ids]
    middle = margin[:, None] - influence * margin
    swing = np.abs(influence) * width

    def transition(a):
        return np.clip(0.5 + a / 0.24, 0.0, 1.0)

    gap = transition(middle + swing) - transition(middle - swing)
    np.fill_diagonal(gap, 0.0)
    return np.sum(gap**2, axis=0) + 0.01 * reduce


class Investigation:
    """Bounded active design over an unlabeled matrix of observations.

    Methods other than consequence and disabled protection exist for research
    controls. The session API always enforces historical protection.
    """

    def __init__(self, bank, prior, protected, *, width=0.45):
        x, b, d = bank
        self.ids = np.flatnonzero(
            (b != 0) & (b + d != 0) & (np.sign(b) != np.sign(b + d))
        )
        self.raw = design(x[self.ids])
        self.cut = -b[self.ids] / d[self.ids]
        self.full = np.sign(d[self.ids])
        self.direction = coefficients(prior, x.shape[1])
        self.prior = prior
        self.basis = project(self.raw, protected)
        self.kernel = self.basis @ self.basis.T
        self.available = np.ones(len(self.ids), dtype=bool)
        self.trace = []
        self._steps = []
        self.width = width
        self.n = 0

    def choose(self, method="consequence", *, rng=None):
        eligible = self.available & (np.diag(self.kernel) > 1e-9)
        if not eligible.any():
            return None
        if method == "random":
            return int(rng.choice(np.flatnonzero(eligible)))
        scores = _scores(
            method,
            eligible,
            self.raw @ self.direction,
            self.cut,
            self.kernel,
            self.width,
        )
        if not np.isfinite(scores).all():
            raise ArithmeticError("Invalid value of information")
        return int(np.flatnonzero(eligible)[np.argmax(scores)])

    def observe(self, i, outcome):
        if not self.available[i] or self.kernel[i, i] <= 1e-9:
            raise ValueError("Ineligible query")
        if outcome not in ("yes", "no", None):
            raise ValueError("Expected yes, no or None")
        row = self.raw[i]
        t = float(self.cut[i])
        self.available[i] = False
        a = float(row @ self.direction)
        index = int(self.ids[i])
        item = dict(
            index=index,
            threshold=t,
            before=float(np.clip(a, 0.0, 1.0)),
            outcome=outcome,
            action="unresolved",
        )
        # Count other pool requests whose endpoint choice would depend on the verdict.
        change = self.kernel[:, i] / self.kernel[i, i]
        margin = self.raw @ self.direction - self.cut
        middle = margin - change * margin[i]
        item["other_switches"] = int(
            np.count_nonzero(
                self.available & (np.abs(middle) < np.abs(change) * self.width)
            )
        )
        item["innovation_norm"] = float(np.sqrt(self.kernel[i, i]))
        self.trace.append(item)
        if outcome is None:
            return
        apply = (outcome == "yes") == bool(self.full[i] > 0)
        target = t + (self.width if apply else -self.width)
        axis = self.basis[i].copy()
        norm = self.kernel[i, i]
        influence = self.kernel[:, i].copy() / norm
        self._steps.append(
            (i, axis / norm, -2 * self.width if apply else 2 * self.width)
        )
        self.direction += (target - a) * axis / norm
        item["moved_others"] = int(
            np.count_nonzero(
                self.available
                & (np.sign(margin) != np.sign(margin + influence * (target - a)))
            )
        )
        # Schur complement. Future movements are also orthogonal to this review.
        self.basis -= influence[:, None] * axis
        self.kernel -= norm * np.outer(influence, influence)
        item.update(
            action="apply" if apply else "preserve",
            after=float(np.clip(target, 0.0, 1.0)),
        )
        self.n += 1

    def policy(self):
        if not self.n:
            return self.prior
        return Isolation(
            "conditional", float(self.direction[0]), tuple(self.direction[1:])
        )

    def alternate_deltas(self):
        """One column per verified review, holding all selected identities fixed.

        Changing an earlier target also changes the residuals of later queries.
        Propagate those changes through the same orthogonal interpolation.
        """
        change = np.zeros((len(self.direction), self.n))
        for j, (i, unit, flip) in enumerate(self._steps):
            if j:
                change[:, :j] -= np.outer(unit, self.raw[i] @ change[:, :j])
            change[:, j] = unit * flip
        if not np.isfinite(change).all():
            raise ArithmeticError("Invalid review influence")
        return change

    def reviewed_losses(self, bank, policy):
        x, b, d = bank
        answers = np.sign(b + policy.strength(x) * d)
        return sum(
            int(answers[r["index"]] != (1 if r["outcome"] == "yes" else -1))
            for r in self.trace
            if r["outcome"] is not None
        )


def discover(learner, pool, *, review, limit):
    if (
        learner._frozen
        or not learner._events
        or learner._events[-1]["receipt"]["decision"] != "isolate"
    ):
        raise ValueError("Start with an isolated private receiver")
    if len(learner._events) >= learner.budget.max_lessons:
        raise ValueError("Lesson limit reached")
    if not callable(review):
        raise TypeError("Provide a review callback")
    if limit is None:
        limit = learner.budget.discovery_reviews
    if type(limit) is not int or not 1 <= limit <= learner.budget.discovery_reviews:
        raise ValueError("Exceeds review budget")
    if isinstance(pool, (str, bytes)):
        raise ValueError("Supply unlabeled prompts")
    capacity = min(512, learner.budget.reads, 4194304 // len(learner._weights))
    prompts = [clean(p) for p in bounded(pool, capacity)]
    hashes = {key(p) for p in prompts}
    known = learner._exposure.keys
    if len(hashes) != len(prompts) or known & hashes:
        raise ValueError("Repeated or previously exposed pool")
    if sum(map(len, prompts)) > 500000:
        raise ValueError("Pool text exceeds journal budget")
    prior = learner._isolation
    w = learner._weights
    records = learner._anchors
    learner._expose("discovery", hashes)
    bank = measure(prompts, learner.read, w)
    active = Investigation(bank, prior, anchors(records, w))
    for _ in range(limit):
        i = active.choose()
        if i is None:
            break
        p = prompts[int(active.ids[i])]
        a = review(p)
        if a is not None:
            if type(a) is not str or a not in ("yes", "no"):
                raise ValueError("Review must return yes, no or None")
            if (
                learner.verify(p, a) is not True
                or learner.verify(p, "no" if a == "yes" else "yes") is not False
            ):
                raise ValueError("Unverified review")
        active.observe(i, a)
    stats = dict(
        reads=len(prompts),
        limit=limit,
        disagreements=len(active.ids),
        reviews=len(active.trace),
        verified=active.n,
        trace=active.trace,
    )
    if not active.n:
        return dict(decision="abstain", reason="no_verified_switch", **stats)
    try:
        policy = active.policy()
    except ValueError:
        return dict(decision="abstain", reason="unstable_update", **stats)
    check = preserve(records, w, policy, prior)
    check["review_losses"] = active.reviewed_losses(bank, policy)
    if check["losses"] or check["review_losses"] or check["max_drift"] > 1e-7:
        return dict(
            decision="abstain", reason="interference", protection=check, **stats
        )
    receipt = dict(
        decision="discover",
        **stats,
        parent=learner._events[-1]["id"],
        source=digest(prompts),
        policy=digest(asdict(policy)),
        weights=digest(w.tolist()),
        protection=check,
    )
    learner._alternate_deltas = active.alternate_deltas()
    learner._history.append((w, len(learner._past)))
    learner._events.append(
        dict(rows=[], pool=prompts, receipt=receipt, id=digest(receipt))
    )
    learner._prior_isolation = prior
    learner._isolation = policy
    learner._audit = None
    return learner.history[-1]


def replay(learner, event):
    prompts = event["pool"]
    receipt = event["receipt"]
    records = iter(receipt["trace"])

    def review(p):
        item = next(records, None)
        if item is None or prompts[item["index"]] != p:
            raise ValueError("Review path differs")
        return item["outcome"]

    return learner.discover(prompts, review=review, limit=receipt["limit"])


def reach(x, base, motion, policy, deltas):
    """Finite range over hypothetical verdicts for the same chosen prompts."""
    raw = float(policy.offset + x @ np.asarray(policy.direction))
    flips = np.r_[1.0, x] @ deltas
    low, high = np.clip(
        [raw + np.minimum(flips, 0).sum(), raw + np.maximum(flips, 0).sum()], 0.0, 1.0
    )
    lo, hi = sorted((float(base + low * motion), float(base + high * motion)))
    return dict(
        verified=len(flips),
        min_strength=float(low),
        max_strength=float(high),
        min_margin=lo,
        max_margin=hi,
        answer_can_change=bool(np.sign(lo) != np.sign(hi)),
    )
