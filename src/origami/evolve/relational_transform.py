"""Opt-in binary residual adapter. Fit on training activations only."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


def _array(x, ndim):
    x = np.asarray(x)
    if (
        x.ndim != ndim
        or x.dtype.kind not in "fiu"
        or min(x.shape) == 0
        or x.size > 32_000_000
        or not np.isfinite(x).all()
        or np.max(np.abs(x.astype(float))) > 1e10
    ):
        raise ValueError(
            "Expected finite, bounded real activations of the specified shape"
        )
    return x.astype(np.float64, copy=False)


def _scalar(x, low, high):
    if (
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (float, int, np.integer, np.floating))
        or not low <= x <= high
        or not math.isfinite(x)
    ):
        raise ValueError(f"Expected a finite number in [{low}, {high}]")
    return float(x)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def _edges(fields, center):
    u = _unit(fields - center)
    i, j = np.triu_indices(fields.shape[1], 1)
    return (u @ u.swapaxes(1, 2))[:, i, j]


def _dual(kernel, targets, ridge):
    scale = np.trace(kernel) / len(kernel)
    if scale < 1e-12:
        raise ValueError("Training data contain no usable variation")
    return np.linalg.solve(kernel + np.eye(len(kernel)) * scale * ridge, targets)


@dataclass(frozen=True, eq=False)
class RelationalTransform:
    """Learn a bounded write into an existing binary receiver.

    Supply aligned early states for every field and later states at the
    decision token. The first outcome has index 0. Gradients point toward
    increasing its logit relative to outcome 1. Scores are uncalibrated.
    With fixed=True a passing preference uses the full selected dose.
    Fit once and freeze dose and thresholds before independent assessment.
    """

    width: int
    center: np.ndarray
    offset: np.ndarray
    linear: np.ndarray
    interaction: np.ndarray
    context: np.ndarray
    scope: np.ndarray
    direction: np.ndarray

    def __post_init__(self):
        if type(self.width) is not int or not 2 <= self.width <= 16:
            raise ValueError("Expected 2 to 16 input slots")
        pairs = self.width * (self.width - 1) // 2
        for name in (
            "center",
            "offset",
            "linear",
            "interaction",
            "context",
            "scope",
            "direction",
        ):
            value = _array(
                getattr(self, name), 2 if name == "interaction" else 1
            ).copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if (
            self.offset.size != pairs
            or self.linear.size != pairs
            or self.interaction.shape != (pairs, pairs)
            or self.scope.shape != self.context.shape
            or self.direction.shape != self.context.shape
            or not math.isclose(np.linalg.norm(self.direction), 1.0, rel_tol=1e-7)
        ):
            raise ValueError("Incompatible operator dimensions or non-unit direction")

    @classmethod
    def fit(cls, fields, states, answers, gradients, *, protected, ridge=0.03, order=2):
        """Fit an interaction, a context gate and a shared residual direction.

        fields [n, slots, d], states and gradients [n, h], answers [n].
        protected [m, h] are states where the update should be suppressed.
        No answer from a protected row is needed.
        """
        x, h, g, p = (
            _array(fields, 3),
            _array(states, 2),
            _array(gradients, 2),
            _array(protected, 2),
        )
        y = np.asarray(answers)
        if (
            y.shape != (len(x),)
            or y.dtype.kind not in "iu"
            or set(y.tolist()) != {0, 1}
            or not 2 <= x.shape[1] <= 16
            or len(x) != len(h)
            or g.shape != h.shape
            or h.shape[1] != p.shape[1]
            or len(x) + len(p) > 2048
        ):
            raise ValueError(
                "Check field count, aligned binary examples, gradients and protected states"
            )
        if type(order) is not int or order not in (1, 2):
            raise ValueError("Choose order 1 or 2")
        ridge = _scalar(ridge, 1e-6, 100)
        center = x.mean((0, 1))
        edges = _edges(x, center)
        offset = edges.mean(0)
        e = edges - offset
        gram = e @ e.T
        kernel = gram + (gram * gram if order == 2 else 0)
        signs = 1.0 - 2.0 * y
        # Equal total target weight for either label.
        target = (signs - signs.mean()) / (1 + abs(signs.mean()))
        dual = _dual(kernel, target, ridge)
        linear = dual @ e
        interaction = (e.T * dual) @ e
        if order == 1:
            interaction.fill(0)
        if np.linalg.norm(kernel @ dual) < 1e-7:
            raise ValueError("The selected features cannot separate these labels")
        context = (h.mean(0) + p.mean(0)) / 2
        features = _unit(np.concatenate((h, p)) - context)
        intent = np.r_[np.ones(len(h)), -np.ones(len(p))]
        scope = _dual(features @ features.T, intent, ridge) @ features
        direction = _unit(g).mean(0)
        if np.linalg.norm(direction) < 1e-6 or np.linalg.norm(scope) < 1e-6:
            raise ValueError("No shared receiver direction or distinguishable scope")
        params = [center, offset, linear, interaction, context, scope, _unit(direction)]
        return cls(x.shape[1], *params)

    def _shapes(self, fields, states):
        if (
            len(states.shape) != 2
            or states.shape[1] != self.context.size
            or fields.shape != (states.shape[0], self.width, self.center.size)
        ):
            raise ValueError("Incompatible slot or residual layout")

    def scores(self, fields, states):
        """Return signed preference and signed scope. Positive favors 0 and in-scope."""
        x, h = _array(fields, 3), _array(states, 2)
        self._shapes(x, h)
        e = _edges(x, self.center) - self.offset
        preference = e @ self.linear + ((e @ self.interaction) * e).sum(1)
        return preference, _unit(h - self.context) @ self.scope

    def apply(self, fields, states, *, dose, threshold=0.0, minimum=0.1, fixed=False):
        """Return new float64 states, without mutating the supplied activations."""
        if type(fixed) is not bool:
            raise ValueError("fixed must be boolean")
        dose = _scalar(dose, 0, 0.25)
        threshold = _scalar(threshold, -1, 1)
        minimum = _scalar(minimum, 0, 1)
        h = _array(states, 2)
        r, s = self.scores(fields, h)
        use = (s > threshold) & (np.abs(r) > minimum)
        scale = np.where(use, np.sign(r) if fixed else np.clip(r, -1, 1), 0) * dose
        return h + (scale * np.linalg.norm(h, axis=1))[:, None] * self.direction

    def apply_mlx(
        self, fields, states, *, dose, threshold=0.0, minimum=0.1, fixed=False
    ):
        """MLX forward on floating tensors. Returns float32 states before native casting."""
        import mlx.core as mx

        if type(fixed) is not bool:
            raise ValueError("fixed must be boolean")
        dose = _scalar(dose, 0, 0.25)
        threshold = _scalar(threshold, -1, 1)
        minimum = _scalar(minimum, 0, 1)
        self._shapes(fields, states)
        types = (mx.float16, mx.bfloat16, mx.float32)
        if not all(t.dtype in types for t in (fields, states)) or not len(states):
            raise ValueError("Expected nonempty MLX floating activations")
        h = states.astype(mx.float32)
        x = fields.astype(mx.float32)
        if (
            x.size > 32_000_000
            or h.size > 32_000_000
            or not (mx.all(mx.abs(x) <= 1e10) & mx.all(mx.abs(h) <= 1e10)).item()
        ):
            raise ValueError("Expected finite bounded states")

        def tensor(a):
            return mx.array(a.astype(np.float32))

        def unit(a):
            return a / mx.maximum(mx.linalg.norm(a, axis=-1, keepdims=True), 1e-10)

        u = unit(x - tensor(self.center))
        i, j = np.triu_indices(self.width, 1)
        e = (u @ u.transpose(0, 2, 1))[:, mx.array(i), mx.array(j)] - tensor(
            self.offset
        )
        r = e @ tensor(self.linear) + ((e @ tensor(self.interaction)) * e).sum(1)
        s = unit(h - tensor(self.context)) @ tensor(self.scope)
        use = (s > threshold) & (mx.abs(r) > minimum)
        scale = mx.where(use, mx.sign(r) if fixed else mx.clip(r, -1, 1), 0) * dose
        return h + (scale * mx.linalg.norm(h, axis=1))[:, None] * tensor(self.direction)
