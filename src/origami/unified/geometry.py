"""Paired native representations. No optional frameworks imported at module load."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import numpy as np

from ..evolve import Evolve, EvolveConfig
from ..evolve.job import _open
from ..evolve.runtime import ledger
from ..evolve.runtime.acquisition import synthesize


@dataclass(frozen=True)
class Geometry:
    """A fixed receiver's ordered, last-prompt vectors and their measured effects."""

    states: np.ndarray
    profile: str
    revision: str | None = None

    def __post_init__(self):
        x = np.array(self.states, dtype=np.float32, copy=True)
        if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Use a finite nonempty matrix")
        x.flags.writeable = False
        object.__setattr__(self, "states", x)

    @property
    def differences(self):
        """Odd rows minus preceding even rows, preserving the caller's signed order."""
        if len(self.states) % 2:
            raise ValueError("Use complete adjacent pairs")
        return self.states[1::2] - self.states[::2]

    def agreement(self):
        """Cosine against a leave-one-pair-out mean direction. Zero contrasts are undefined."""
        d = self.differences.astype(float)
        if len(d) < 2:
            raise ValueError("Need two or more pairs")
        other = d.sum(0) - d
        denom = np.linalg.norm(other, axis=1) * np.linalg.norm(d, axis=1)
        return [
            float(np.clip(v / t, -1, 1)) if t > 0 else None
            for v, t in zip((other * d).sum(1), denom)
        ]

    def reconstruct(self, answers, queries):
        """Fit a difference reader on teaching vectors and predict labels for other prompts."""
        if not isinstance(queries, Geometry) or (
            self.profile,
            self.revision,
            self.states.shape[1],
        ) != (queries.profile, queries.revision, queries.states.shape[1]):
            raise ValueError("Geometry belongs to different model states")
        if (
            len(self.states) > 256
            or len(self.states) % 2
            or isinstance(answers, str)
            or len(answers) != len(self.states)
            or not all(isinstance(s, str) and s.strip() for s in answers)
            or any(a == b for a, b in zip(answers[::2], answers[1::2]))
        ):
            raise ValueError(
                "Use up to 128 teaching pairs with distinct nonempty labels"
            )

        def norm(x):
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

        head = synthesize(norm(self.states), answers)
        scores = norm(queries.states) @ head["weights"] + head["bias"]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite result")
        return [head["labels"][i] for i in scores.argmax(1)]


@contextmanager
def decoder(model, *, skill=None, weight_gb=10, tokens=16):
    if skill is None:
        with Evolve(
            str(model.path),
            backend=model.backend,
            config=EvolveConfig(depth=1, rank=1, tokens=tokens),
            max_weight_gb=weight_gb,
        ) as net:
            yield net, None
        return
    state, entries = ledger.load(model.directory)
    key = state["active"].get(skill)
    if key is None or entries[key]["method"] != "native":
        raise ValueError(
            "Choose an approved native revision for representation measurements"
        )
    binding = state["binding"]
    if model.backend not in ("auto", binding["backend"]):
        raise ValueError("Wrong backend")
    with _open(str(model.path), binding["backend"], binding["settings"]) as net:
        if binding["base"] != net.profile:
            raise ValueError("Wrong base checkpoint")
        ledger.mount(model.directory, net, entries[key])
        yield net, key


def measure(model, prompts, *, skill=None, weight_gb=10):
    """Capture pre-final-block states with independent prompts and no target tokens."""
    with decoder(model, skill=skill, weight_gb=weight_gb) as (net, key):
        net._prompts(prompts, set())
        return Geometry(
            np.vstack([net.relation_states([text]) for text in prompts]),
            net.profile,
            key,
        )
