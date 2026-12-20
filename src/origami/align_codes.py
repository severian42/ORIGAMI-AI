"""Local coordinate changes from repeated examples."""
import numpy as np


def _shift(old, new):
    old, new = np.asarray(old, float), np.asarray(new, float)
    if (
        old.shape != new.shape
        or old.ndim != 3
        or not len(old)
        or not np.isfinite(old).all()
        or not np.isfinite(new).all()
    ):
        raise ValueError("expected matching finite reference sets")
    return (new - old).mean(0)


def translate(old, new, queries):
    """Express new-format queries in the coordinates of old-format keys."""
    return np.asarray(queries, float) - _shift(old, new)


def remove_shift(keys, queries, old, new):
    """Forget the direction of format change in each view."""
    u = _shift(old, new)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1.0e-10)

    def strip(x):
        return x - (x * u).sum(-1, keepdims=True) * u

    return strip(keys), strip(queries)
