"""Decide safety of an edit with partial support observations. Four-state sum only."""

from dataclasses import dataclass
from itertools import product, combinations
from .protected import symbols, signatures


@dataclass(frozen=True)
class UncertainPage:
    before: tuple
    after: tuple
    candidates: tuple

    @classmethod
    def infer(cls, before, after, design, observations, errors=0):
        a, b = symbols(before), symbols(after)
        if a.ndim != 1 or len(a) not in (4, 8) or a.shape != b.shape:
            raise ValueError("Expected paired registers of equal width")
        if errors not in (0, 1):
            raise ValueError("Choose error radius zero or one")
        if len(design) == 0:
            if len(observations):
                raise ValueError("Responses without probes")
            candidates = (tuple(combinations(range(len(a)), 2)),) * 4
        else:
            pairs, book = signatures(design)
            y = symbols(observations)
            if len(design[0]) != len(a) or y.shape != (len(design), 4):
                raise ValueError("Profiles must match probes")
            good = (y.T[:, None, :] != book).sum(2) <= errors
            if not good.any(1).all():
                raise ValueError("Profile incompatible with the assumed law")
            candidates = tuple(tuple(map(tuple, pairs[row].tolist())) for row in good)
        return cls(tuple(a.tolist()), tuple(b.tolist()), candidates)

    def transitions(self):
        return tuple(
            frozenset(
                (self.before[i] ^ self.before[j], self.after[i] ^ self.after[j])
                for i, j in choices
            )
            for choices in self.candidates
        )


@dataclass(frozen=True)
class Certificate:
    possible: frozenset

    @property
    def verdict(self):
        if not self.possible:
            raise ValueError("No compatible world")
        changes = {x != y for x, y in self.possible}
        return (
            "unknown"
            if len(changes) > 1
            else ("changes" if True in changes else "safe")
        )


def certify(pages, start, *, coupled=True):
    """Every page is independent. Repeated physical pages need a joint constraint solver."""
    if type(start) != int or not 0 <= start < 4:
        raise ValueError("Invalid request")
    states = {(start, start)}
    for page in pages:
        transitions = page.transitions()
        left = [{x for x, _ in s} for s in transitions]
        right = [{y for _, y in s} for s in transitions]
        following = set()
        for q, r in states:
            if coupled and q == r:
                following.update(transitions[q])
            else:
                following.update(product(left[q], right[r]))
        states = following
    return Certificate(frozenset(states))


def screen_edit(prefix, width, slot, query):
    """Check a single downstream register edit with one noiseless membership probe.

    prefix is the already calibrated sequence BEFORE the edited page.
    query applies a temporary probe to that page only. A hit may later rejoin.
    Results are ordered by the four possible starting requests.
    """
    from .protected import follow

    if width not in (4, 8) or type(slot) != int or not 0 <= slot < width:
        raise ValueError("Invalid register")
    prefix = tuple(prefix)
    obs = symbols(query(tuple(int(i == slot) for i in range(width))))
    if obs.shape != (4,) or (obs > 1).any():
        raise ValueError("Invalid membership response")
    result = []
    for q in range(4):
        trace = follow(prefix, q)
        address = trace[-1] if trace else q
        result.append("unknown" if obs[address] else "safe")
    return tuple(result)
