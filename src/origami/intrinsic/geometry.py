"""Infer a shared read direction using only the observable joint response."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Direction:
    mode: str
    weights: tuple

    def __post_init__(self):
        w = np.asarray(self.weights)
        if w.shape != (15,) or not np.isfinite(w).all() or not np.any(w):
            raise ValueError(
                "Expected fifteen finite nonzero-in-aggregate coefficients"
            )

    def project(self, similarity):
        return contrast(similarity, self.mode) @ np.asarray(self.weights)


def contrast(scores, mode):
    """Alternating under local reindexing. No other desk enters this calculation."""
    a = np.asarray(scores, np.float64)
    if a.shape[-2:] != (2, 15) or not np.isfinite(a).all():
        raise ValueError("Invalid response geometry")
    if mode == "angular":
        a = -np.sqrt(np.maximum(1.0e-8, 2 - 2 * a))
    elif mode == "relative":
        a = -np.log(np.maximum(1.0e-6, 1.0 - a))
    elif mode == "saturated":
        return np.tanh(12 * (a[..., 1, :] - a[..., 0, :]))
    elif mode != "linear":
        raise ValueError("Unknown geometry")
    return a[..., 1, :] - a[..., 0, :]


def designs(scores, target, method):
    """Same 64 settings for an answer-weighted moment and supervised tensor regression."""
    signs = np.asarray(target, float)
    if not np.isin(signs, (-1, 1)).all() or scores.shape != (len(signs), 2, 2, 15):
        raise ValueError("Expected joint signs and two local measurements per case")
    for mode in ("linear", "angular", "relative", "saturated"):
        raw = contrast(scores, mode)
        for scale in (False, True):
            sd = (
                np.sqrt(np.mean(raw**2, (0, 1)) + 1e-9)
                if scale
                else np.ones(raw.shape[-1])
            )
            X = raw / sd
            X /= np.sqrt(np.mean(X**2))
            a, b = X[:, 0], X[:, 1]
            # The full order orbit kills main effects for equality. Exchange the desk roles too.
            T = (a[:, :, None] * b[:, None, :] + b[:, :, None] * a[:, None, :]) / 2
            M = (T * signs[:, None, None]).mean(0)
            C = (a.T @ a + b.T @ b) / (2 * len(a))
            if method == "ridge":
                U, S, V = np.linalg.svd(T.reshape(len(a), -1), full_matrices=False)
            for lam in (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
                if method == "inverse":
                    v, P = np.linalg.eigh(C + lam * np.eye(len(C)))
                    H = (P * (1 / np.sqrt(v))) @ P.T
                    _, basis = np.linalg.eigh(H @ M @ H)
                    w = H @ basis[:, -1]
                elif method == "ridge":
                    B = (V.T @ ((S / (S * S + lam * len(a))) * (U.T @ signs))).reshape(
                        C.shape
                    )
                    _, basis = np.linalg.eigh((B + B.T) / 2)
                    w = basis[:, -1]
                else:
                    raise ValueError("Expected inverse or ridge")
                w = w / sd
                w /= np.sqrt(np.mean((raw @ w) ** 2) + 1.0e-9)
                # Orientation is unidentifiable from pair labels. Convention for local inspection only.
                if w.sum() < 0:
                    w = -w
                yield Direction(mode, tuple(w)), dict(scale=scale, lam=lam)


def tune(fit, y, dev, yd, method):
    if method == "single":
        candidates = (
            (Direction("linear", tuple(w)), {"band": j})
            for j, w in enumerate(np.eye(15))
        )
    else:
        candidates = designs(fit, y, method)
    grid = []
    for d, hyp in candidates:
        a = d.project(dev)
        joint = np.prod(a, axis=1)
        u = joint / (np.sqrt(np.mean(np.prod(d.project(fit), axis=1) ** 2)) + 1e-9)
        score = (int(np.sum(yd * joint > 0)), float(-np.logaddexp(0, -yd * u).mean()))
        grid.append(dict(mode=d.mode, weights=d.weights, score=score, **hyp))
    best = max(grid, key=lambda x: x["score"])
    return Direction(best["mode"], tuple(best["weights"])), grid
