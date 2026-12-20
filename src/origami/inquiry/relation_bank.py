"""Local, inspectable memory of four-entry maps. No LLM required for exact composition."""
from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .compositional import COLORS, validate

_RULES = np.array(list(permutations(range(4))), np.int32)
_MATRICES = np.eye(4)[_RULES]


@dataclass(frozen=True)
class Evidence:
    destinations: tuple
    score_gap: float
    local_collisions: int
    changed_slots: tuple


def infer_card(scores, *, one_to_one):
    """Project a 4 by 4 score matrix. The gap is a score difference, not probability."""
    x = np.asarray(scores, dtype=float)
    if x.shape != (4, 4) or not np.isfinite(x).all():
        raise ValueError('Expected finite 4 by 4 match scores')
    row = x.argmax(1)
    if one_to_one:
        joint = _MATRICES.reshape(24, 16) @ x.ravel()
        top = np.argsort(-joint, kind='stable')
        card = _RULES[top[0]]
        gap = float(joint[top[0]] - joint[top[1]])
    else:
        card = row
        gap = float(np.min(np.diff(np.sort(x, axis=1)[:, -2:], axis=1)))
    changed = tuple(np.flatnonzero(card != row).tolist())
    return Evidence(tuple(card.tolist()), gap, 4 - len(set(row)), changed)


@dataclass(frozen=True)
class RelationBank:
    cards: tuple
    evidence: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'cards', tuple(validate(row) for row in self.cards))
        if not self.cards:
            raise ValueError('Provide at least one map')
        if self.evidence and len(self.cards) != len(self.evidence):
            raise ValueError('Need one evidence record per map')

    @classmethod
    def from_text(cls, pairs, *, one_to_one, encoder=None):
        """Match two lists of four short requests for each stage."""
        pairs = list(pairs)
        if not pairs or any(len(pair) != 2 or any(len(d) != 4 for d in pair) for pair in pairs):
            raise ValueError('Each stage needs a left and right list of four requests')
        notes = [s for pair in pairs for desk in pair for s in desk]
        if not all(isinstance(s, str) and s.strip() and len(s) <= 112 for s in notes):
            raise ValueError('Use nonempty requests up to 112 characters')
        if encoder is None:
            from .synthesis_reader import MiniEncoder
            encoder = MiniEncoder()
        e = np.asarray(encoder(notes)).reshape(len(pairs), 2, 4, -1)
        scores = e[:, 0] @ e[:, 1].swapaxes(1, 2)
        logs = tuple(infer_card(x, one_to_one=one_to_one) for x in scores)
        return cls(tuple(a.destinations for a in logs), logs)

    def compile(self):
        """Read all starts. Prefix sizes reveal when distinct starts become indistinguishable."""
        state = np.arange(4)
        sizes = []
        for card in self.cards:
            state = np.asarray(card)[state]
            sizes.append(len(set(state)))
        return dict(mapping=dict(zip(COLORS, [COLORS[i] for i in state])),
                    distinct_per_stage=sizes)

    def follow(self, start, *, reader=None, method='rival', feedback='token'):
        if start not in COLORS:
            raise ValueError(COLORS)
        if reader is not None:
            return reader.follow(self.cards, start, method=method, feedback=feedback)
        i = COLORS.index(start)
        trace = []
        for card in self.cards:
            i = card[i]
            trace.append(COLORS[i])
        return dict(answer=trace[-1], trace=trace)

    def read_back(self, reader, *, one_to_one, method='rival'):
        """Alternative to serial inference. Four paid reads per card, with explicit prior."""
        if one_to_one and any(len(set(c)) != 4 for c in self.cards):
            raise ValueError('This memory contains non-injective rules')
        batch = np.repeat(np.array(self.cards, np.int32), 4, axis=0)[:, None, :]
        start = np.tile(np.arange(4, dtype=np.int32), len(self.cards))
        z = reader.batch(batch, start, method=method, feedback='restricted')
        logs = tuple(infer_card(a, one_to_one=one_to_one)
                     for a in z['scores'].reshape(-1, 4, 4))
        return RelationBank(tuple(r.destinations for r in logs), logs)
