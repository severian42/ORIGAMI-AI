"""Reconstruct a unit endpoint from directed changes, before seeing choices."""

from dataclasses import dataclass, field
import numpy as np
from .direction import unit


@dataclass(frozen=True)
class Target:
    profile: str
    layers: tuple[int, ...]
    width: int
    payload: bytes = field(repr=False)
    support: tuple[int, ...]
    disagreement: tuple[float, ...]
    unique_support: tuple[int, ...] | None = None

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
    votes = []
    weights = []
    for source, transforms in paths:
        x = unit(states[source][:, 0].astype(float))
        w = np.ones(len(layers))
        for r in transforms:
            d = r.vectors.astype(float)
            distance = -2 * (x * d).sum(1)
            w = np.minimum(w, r.coherence) * (distance > 1e-5)
            x = unit(x + distance[:, None] * d)
        votes.append(x)
        weights.append(w)
    w = np.asarray(weights)
    if np.any(w.sum(0) == 0):
        raise ValueError(
            "No inward direction at a measured layer. Supply another reference."
        )
    w /= w.sum(0)
    # Weighted extrinsic least squares on each sphere.
    mean = (w[..., None] * np.asarray(votes)).sum(0)
    disagreement = 1 - np.clip(np.linalg.norm(mean, axis=1), 0, 1)
    if np.any(disagreement > max_disagreement):
        raise ValueError("Inconsistent endpoint constraints")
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
    return Target(
        profile,
        layers,
        width,
        unit(mean).astype("<f4").tobytes(),
        tuple(map(int, (w > 0).sum(0))),
        tuple(map(float, disagreement)),
        unique,
    )
