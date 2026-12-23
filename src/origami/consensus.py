"""Check whether a verifier earns its cost on an independent shadow queue."""

import math
from .fusion import _labels


def _votes(first, second):
    if not isinstance(first, (list, tuple)) or not 1 <= len(first) <= 4096:
        raise ValueError("Supply 1–4096 decisions")
    a, b = (_labels(s, len(first)) for s in (first, second))
    return [x if x == y else None for x, y in zip(a, b)]


class ConsensusGate:
    """Confirm a veto against two-prompt agreement. None means defer or no vote.

    Fit once after all upstream decisions are frozen. Use new groups for final testing.
    Only an explicit conflicting vote may turn agreement into review.
    """

    def __init__(self, *, false_cost=1.0, review_cost=1.0, probe_cost=0.0):
        for v in (false_cost, review_cost, probe_cost):
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1e6:
                raise ValueError("Use finite nonnegative costs up to 1e6")
        if not false_cost or not review_cost:
            raise ValueError(
                "Wrong answers and unnecessary reviews need positive costs"
            )
        self._costs = (false_cost, review_cost, probe_cost)
        self._groups = set()

    @property
    def enabled(self):
        if not self._groups:
            raise RuntimeError("Confirm on a separate labeled queue first")
        return self._enabled

    def confirm(self, first, second, verifier, expected, *, groups):
        """Compare paired losses. Require positive savings even after removing any one group."""
        if self._groups:
            raise RuntimeError("Confirmation is single-use")
        base = _votes(first, second)
        n = len(base)
        check, truth, g = (_labels(s, n) for s in (verifier, expected, groups))
        if None in g or len(set(g)) < 4:
            raise ValueError("Use at least four independent groups")
        false, review, cost = self._costs

        def loss(pred, y):
            return 0 if pred == y else review if pred is None else false

        def counts(p):
            return dict(
                correct=sum(x == y for x, y in zip(p, truth)),
                false_answers=sum(x is not None and x != y for x, y in zip(p, truth)),
                unnecessary_reviews=sum(
                    x is None and y is not None for x, y in zip(p, truth)
                ),
            )

        savings = dict.fromkeys(g, 0.0)
        after = []
        eligible = missing = fixed = broken = 0
        for k, b, v, y in zip(g, base, check, truth):
            c = b if v is None or v == b else None
            after.append(c)
            eligible += int(b is not None)
            missing += int(b is not None and v is None)
            fixed += int(c == y and b != y)
            broken += int(c != y and b == y)
            savings[k] += loss(b, y) - loss(c, y) - cost * (b is not None)
        total = math.fsum(savings.values())
        worst = total - max(savings.values())
        self._enabled = min(total, worst) > 1e-9
        self._groups = set(g)
        return dict(
            enabled=self.enabled,
            n=n,
            groups=len(savings),
            eligible=eligible,
            missing_votes=missing,
            corrected=fixed,
            broken=broken,
            consensus=counts(base),
            with_veto=counts(after),
            net_saving=total,
            worst_leave_one_group_out=worst,
        )

    def decide(self, first, second, *, verify=None, groups=None, blocked=None):
        """verify(indices) returns votes for eligible indices only. No call when disabled."""
        from .fusion import _flags

        base = _votes(first, second)
        n = len(base)
        if groups is not None:
            ids = _labels(groups, n)
            if None in ids or self._groups.intersection(ids):
                raise ValueError("Use groups disjoint from confirmation")
        stop = _flags(blocked, n, False)
        eligible = [i for i, b in enumerate(base) if b is not None and not stop[i]]
        votes = {}
        if self.enabled and eligible:
            if not callable(verify):
                raise ValueError("Provide verify(indices) for the enabled veto")
            votes = dict(
                zip(
                    eligible,
                    _labels(verify(tuple(eligible)), len(eligible)),
                    strict=True,
                )
            )
        out = []
        for i, b in enumerate(base):
            reason = "consensus"
            if stop[i]:
                reason = "blocked"
            elif b is None:
                reason = "no agreement"
            elif i in votes:
                reason = (
                    "no vote"
                    if votes[i] is None
                    else "confirmed" if b == votes[i] else "veto"
                )
            out.append(
                dict(
                    answer=None if reason in ("blocked", "veto") else b,
                    reason=reason,
                    queried=i in votes,
                    consensus=b,
                    verifier=votes.get(i),
                )
            )
        return out
