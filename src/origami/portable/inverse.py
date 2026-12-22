"""Reconstruct a unit endpoint from directed changes, before seeing choices."""

from dataclasses import dataclass, field
import numpy as np
from .direction import unit, Transform


class ReconstructionError(ValueError):
    """No endpoint accepted. Inspect diagnostics without weakening the constraints."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = tuple(diagnostics)


@dataclass(frozen=True)
class Target:
    profile: str
    layers: tuple[int, ...]
    width: int
    payload: bytes = field(repr=False)
    support: tuple[int, ...]
    disagreement: tuple[float, ...]
    unique_support: tuple[int, ...] | None = None
    diagnostics: tuple = field(default=(), compare=False, hash=False)

    @property
    def vectors(self):
        return np.frombuffer(self.payload, dtype="<f4").reshape(3, self.width)

    def __post_init__(self):
        if type(self.payload) != bytes or not np.allclose(
            np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5
        ):
            raise ValueError("Invalid target")
        if (
            type(self.support) != tuple
            or len(self.support) != 3
            or not all(type(n) == int and n > 0 for n in self.support)
        ):
            raise ValueError("Invalid target support")
        if self.unique_support is not None and (
            type(self.unique_support) != tuple
            or len(self.unique_support) != 3
            or any(
                type(u) is not int or not 1 <= u <= n
                for u, n in zip(self.unique_support, self.support)
            )
        ):
            raise ValueError("Invalid distinct support")


def solve(states, paths, profile, layers, width, max_disagreement, *, tokens=None):
    # Intersection of a forward ray with the unit sphere. Zero displacement
    # is uninformative. Never silently replace an outward ray with its inverse.
    paths = list(paths)
    if (
        not paths
        or len(paths) > 8
        or type(max_disagreement) not in (int, float)
        or not 0 <= max_disagreement < 1
    ):
        raise ValueError("Use 1–8 paths and a disagreement limit in [0,1)")
    votes, weights, steps = [], [], []
    for source, transforms in paths:
        if not isinstance(transforms, (tuple, list)) or not 1 <= len(transforms) <= 8:
            raise ValueError("Supply 1–8 ordered transforms")
        for r in transforms:
            if not isinstance(r, Transform):
                raise ValueError("Expected a compatible Transform")
            r.require_compatible(profile, layers, width)
        state = np.asarray(states[source])
        if (
            state.ndim != 3
            or state.shape[0] != 3
            or state.shape[1] < 1
            or state.shape[2] != width
            or not np.isfinite(state).all()
        ):
            raise ValueError(
                "Expected finite hidden states with shape (3, positions, width)"
            )
        start = state[:, 0].astype(float)
        x = unit(start)
        w = (np.linalg.norm(start, axis=1) > 1e-10).astype(float)
        detail = [
            dict(first_failure=None if ok else "zero_state", distances=[]) for ok in w
        ]
        for r in transforms:
            d = r.vectors.astype(float)
            distance = -2 * (x * d).sum(1)
            for item, v in zip(detail, distance):
                if item["first_failure"] is None:
                    item["distances"].append(float(v))
                    if v <= 1e-5:
                        item["first_failure"] = "outward" if v < 0 else "tangent"
            w = np.minimum(w, r.coherence) * (distance > 1e-5)
            x = unit(x + distance[:, None] * d)
        votes.append(x)
        weights.append(w)
        steps.append(detail)
    w = np.asarray(weights)
    total = w.sum(0)
    w /= np.where(total == 0, 1.0, total)
    mean = (w[..., None] * np.asarray(votes)).sum(0)
    disagreement = 1 - np.clip(np.linalg.norm(mean, axis=1), 0, 1)
    # Count distinct source + ordered direction sequences. Repeating a
    # constraint can reweight the estimate but adds no independent observation.
    paths_by_key = [
        (tokens[s] if tokens is not None else s, tuple(t.payload for t in ts))
        for s, ts in paths
    ]
    unique = tuple(
        len({key for key, weight in zip(paths_by_key, col) if weight > 0})
        for col in w.T
    )
    diagnostics = []
    for j, layer in enumerate(layers):
        reasons = {row[j]["first_failure"] for row in steps}
        if total[j] == 0:
            status = next(iter(reasons)) if len(reasons) == 1 else "no_support"
        else:
            status = "inconsistent" if disagreement[j] > max_disagreement else "ok"
        diagnostics.append(
            dict(
                layer=layer,
                status=status,
                support=int((w[:, j] > 0).sum()),
                unique_support=unique[j],
                disagreement=float(disagreement[j]) if total[j] else None,
                paths=[
                    dict(**row[j], weight=float(w[i, j])) for i, row in enumerate(steps)
                ],
            )
        )
    if np.any(total == 0):
        raise ReconstructionError(
            "No inward direction at a measured layer. Supply another reference.",
            diagnostics,
        )
    if np.any(disagreement > max_disagreement):
        raise ReconstructionError("Inconsistent endpoint constraints", diagnostics)
    return Target(
        profile,
        layers,
        width,
        unit(mean).astype("<f4").tobytes(),
        tuple(map(int, (w > 0).sum(0))),
        tuple(map(float, disagreement)),
        unique,
        tuple(diagnostics),
    )
