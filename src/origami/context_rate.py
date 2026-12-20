"""Joint uncertainty over symbol assignments, category mappings and switching rate."""

import numpy as np
from .relational_memory_v2 import RelationalMemoryV2, LOOKUP


class ContextRateMemory(RelationalMemoryV2):
    """Bayesian mixture of constant rates for one stream, with shared online questions."""

    def __init__(self, *, rates=(0.0, 0.025, 0.09), noise=0.1, policy="risk", window=6):
        super().__init__(noise=noise, policy=policy, window=window)
        if not len(rates):
            raise ValueError("supply at least one rate")
        self.filters = [
            RelationalMemoryV2(hazard=h, noise=noise, window=window) for h in rates
        ]
        self.weights = np.ones(len(rates)) / len(rates)
        self.rates = np.array(rates)

    @property
    def expected_rate(self):
        return float(self.weights @ self.rates)

    def _mix(self):
        self.p = sum(w * f.p for w, f in zip(self.weights, self.filters))
        self.pred = sum(w * f.pred for w, f in zip(self.weights, self.filters))
        self.m = None

    @property
    def change(self):
        return float(sum(w * f.change for w, f in zip(self.weights, self.filters)))

    def begin(self, topics):
        for f in self.filters:
            f.begin(topics)
        self.active = True
        self._mix()
        return self

    def observe(self, q, answer):
        self._check()
        if (
            not isinstance(q, (int, np.integer))
            or not 0 <= q < 256
            or answer not in (-1, 1)
        ):
            raise ValueError("invalid question or answer")
        likelihood = 1 + self.alpha * answer * LOOKUP[q]
        self.weights *= np.array([np.sum(f.pred * likelihood) for f in self.filters])
        self.weights /= self.weights.sum()
        for f in self.filters:
            f.observe(q, answer)
        self._mix()
        self.count += 1
        return self
