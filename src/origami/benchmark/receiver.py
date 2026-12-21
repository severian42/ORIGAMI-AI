"""Compile a task-specific map from cyclic prompt changes to a model's output space."""

from dataclasses import dataclass
import numpy as np
from .train import aligned


def center(a, axis=-1):
    return a - a.mean(axis=axis, keepdims=True)


def accuracy(logits, y):
    return float(np.mean(logits.argmax(1) == y))


def inverse(state, head, request, bound=0.05):
    """Project requested pairwise score differences onto a bounded state change."""
    if not 0 <= bound <= 0.2:
        raise ValueError("Require bound in [0,.2]")
    # Minimize ||delta|| with centered head @ delta = requested contrast.
    state, head, request = (
        np.asarray(a, dtype=np.float64) for a in (state, head, request)
    )
    if (
        any(a.ndim != 2 or not np.isfinite(a).all() for a in (state, head, request))
        or len(head) < 2
        or state.shape[1] != head.shape[1]
        or request.shape != (len(state), len(head))
    ):
        raise ValueError("Incompatible state, head or request")
    c = center(head, 0)
    if np.linalg.matrix_rank(c, tol=1e-8) != len(head) - 1:
        raise ValueError("Output rows cannot separate the choices")
    delta = center(request - state @ head.T) @ np.linalg.pinv(c, rcond=1e-8).T
    available = bound * np.linalg.norm(state, axis=1, keepdims=True)
    scale = np.minimum(
        1.0, available / np.maximum(1e-15, np.linalg.norm(delta, axis=1, keepdims=True))
    )
    return state + scale * delta, scale[:, 0]


def fit_map(h, y):
    # Removing the item mean eliminates all offsets shared by its rotations.
    n, k, d = h.shape
    a = center(h, 1).reshape(n * k, d)
    labels = (y[:, None] - np.arange(k)) % k
    b = center(np.eye(k)[labels].reshape(n * k, k))
    gram = a.T @ a
    penalty = 0.03 * np.trace(gram) / d
    if penalty <= 1.0e-12:
        raise ValueError("No variation across prompt orders")
    return np.linalg.solve(gram + penalty * np.eye(d), a.T @ b)


@dataclass
class OrderReceiver:
    head: np.ndarray
    mapping: np.ndarray
    shuffled: np.ndarray
    policy: str

    def score(self, h):
        h = np.asarray(h, dtype=np.float64)
        if h.ndim != 3 or h.shape[1:] != self.head.shape or not np.isfinite(h).all():
            raise ValueError("Expected finite (items, rotations, width) states")
        raw = aligned(h @ self.head.T)
        mean = raw.mean(1)
        diff = center(h, 1)
        ridge = aligned(diff @ self.mapping).mean(1)
        shuffled = aligned(diff @ self.shuffled).mean(1)

        # Explicit state change, then read through the ORIGINAL answer rows.
        def reconstruct(logits):
            edited, scale = inverse(h[:, 0], self.head, logits)
            return edited @ self.head.T, scale

        proposal, scale = reconstruct(ridge)
        negative, _ = reconstruct(shuffled)
        out = dict(
            first=raw[:, 0], mean=mean, ridge=ridge, inverse=proposal, shuffled=negative
        )
        out["selected"] = out[self.policy]
        return out, scale

    def save(self, path):
        np.savez(
            path,
            head=self.head,
            mapping=self.mapping,
            shuffled=self.shuffled,
            policy=self.policy,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(a["head"], a["mapping"], a["shuffled"], str(a["policy"].item()))


def compile_receiver(fit, y, dev, truth, head, seed):
    """Compile only on fit rows. Choose a policy on disjoint development items."""
    fit, head = np.asarray(fit, float), np.asarray(head, float)
    y, truth = np.asarray(y), np.asarray(truth)
    if (
        fit.ndim != 3
        or fit.shape[1:] != head.shape
        or len(fit) != len(y)
        or len(dev) != len(truth)
        or min(len(fit), len(dev)) < 2
        or not np.isfinite(fit).all()
        or any(
            a.ndim != 1
            or not np.issubdtype(a.dtype, np.integer)
            or not ((a >= 0) & (a < len(head))).all()
            for a in (y, truth)
        )
    ):
        raise ValueError("Incompatible training data")
    rx = OrderReceiver(
        head,
        fit_map(fit, y),
        fit_map(fit, np.random.default_rng(seed).permutation(y)),
        "first",
    )
    votes, _ = rx.score(dev)
    scores = {k: accuracy(v, truth) for k, v in votes.items() if k != "selected"}
    harms = int(
        np.sum(
            (votes["first"].argmax(1) == truth) & (votes["inverse"].argmax(1) != truth)
        )
    )
    eligible = ["mean", "first"] + ([] if harms else ["inverse"])
    rx.policy = max(eligible, key=scores.get)
    return rx, dict(dev=scores, policy=rx.policy, inverse_harms=harms)
