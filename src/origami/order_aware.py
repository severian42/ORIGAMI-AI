"""Feedback-controlled supervision for an underlying optimizer. No model imports."""

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class OrderController:
    """Observe per-target CE after an update. Return multipliers for the next one.
    Strata 0/1/2 = protected/intermediate/targeted, -1 = ignored.
    The retention guard is an empirical constraint, not a safety guarantee.
    """

    classes: int
    decay: float = 0.92
    low: float = 1.0
    high: float = 1.0
    best: float = 1.0
    steps: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.classes, (int, np.integer))
            or self.classes < 2
            or not 0 <= self.decay < 1
        ):
            raise ValueError("classes or decay")
        if not isinstance(self.steps, (int, np.integer)) or self.steps < 0:
            raise ValueError("invalid step count")
        if (
            not all(
                math.isfinite(x) and 0 <= x <= 2
                for x in (self.low, self.high, self.best)
            )
            or self.best > self.low
        ):
            raise ValueError("invalid controller state")

    def observe(self, ce, strata) -> None:
        """Record detached, unweighted cross-entropies for the next decision."""
        ce = np.asarray(ce, dtype=float)
        g = np.asarray(strata)
        if (
            ce.shape != g.shape
            or g.dtype.kind not in "iu"
            or not np.isfinite(ce).all()
            or (ce < 0).any()
            or not np.isin(g, [-1, 0, 1, 2]).all()
        ):
            raise ValueError("invalid targets")
        for num, key in [(0, "low"), (2, "high")]:
            v = ce[g == num]
            if v.size:
                value = min(2.0, float(v.mean()) / math.log(self.classes))
                setattr(
                    self,
                    key,
                    self.decay * getattr(self, key) + (1 - self.decay) * value,
                )
        self.steps += 1
        self.best = min(self.best, self.low)

    def decision(self) -> tuple[float, float, float]:
        """Return protected, intermediate and high-order loss coefficients."""
        clip = lambda x: max(0.0, min(1.0, x))
        ready = clip((0.95 - self.low) / 0.25) * clip((self.steps - 8) / 12)
        lag = clip((self.high - self.low) / 0.30)
        guard = clip((self.low - self.best - 0.025) / 0.08)
        drive = ready * (0.30 + 0.70 * lag) * (1 - guard)
        # All examples retain at least their original unnormalized coefficient.
        return 1 + 0.65 * guard, 1.0, 1 + 0.80 * drive

    def spectral(self) -> float:
        """Optional bounded post-update strength using previous observations."""
        a, _, b = self.decision()
        return 0.025 if a == 1 and b >= 1.45 and self.steps % 10 == 0 else 0.0

    def weights(self, strata) -> np.ndarray:
        """Map integer group IDs to unnormalized weights, with zero for ignored targets."""
        g = np.asarray(strata)
        if g.dtype.kind not in "iu" or not np.isin(g, [-1, 0, 1, 2]).all():
            raise ValueError("strata")
        return np.array([*self.decision(), 0.0], dtype=np.float32)[g]
