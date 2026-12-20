"""Reusable inference readout for the inverse code experiment."""
import numpy as np


class CodeMemory:
    """Fit once on a local codebook, then score any number of single requests.

    Inputs are frozen representations shaped [items, views, features].
    A query needs the same views and width as the stored keys.
    """

    def __init__(self, keys, targets, penalty=0.3, scale=8.0):
        x = np.asarray(keys, float)
        t = np.asarray(targets, float)
        if (
            x.ndim != 3
            or t.ndim != 2
            or not len(x)
            or len(x) != len(t)
            or not np.isfinite(x).all()
            or not np.allclose(t.sum(1), 1)
            or np.any(t < 0)
            or not (penalty > 0 and scale > 0)
        ):
            raise ValueError("invalid support, targets or settings")
        self.center = x.mean(0)
        features = self._embed(x)
        # Fold the kernel solution into a linear readout in normalized feature space.
        dual = np.linalg.solve(
            features @ features.T + penalty * np.eye(len(x)), t - 1.0 / t.shape[1]
        )
        self.weights = scale * (features.T @ dual)

    def _embed(self, x):
        a = np.asarray(x, float)
        if a.ndim != 3 or a.shape[1:] != self.center.shape or not np.isfinite(a).all():
            raise ValueError("different key schema")
        z = a - self.center
        z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1.0e-10)
        return z.reshape(len(z), -1) / np.sqrt(z.shape[1])

    def scores(self, query):
        return self._embed(query) @ self.weights

    def predict(self, query):
        return self.scores(query).argmax(1)
