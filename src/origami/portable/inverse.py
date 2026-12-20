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


def solve(states, paths, profile, layers, width, max_disagreement):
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
    return Target(
        profile,
        layers,
        width,
        unit(mean).astype("<f4").tobytes(),
        tuple(map(int, (w > 0).sum(0))),
        tuple(map(float, disagreement)),
    )
