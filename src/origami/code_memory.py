"""Read a local code from frozen LFM3 features without updating weights."""

import numpy as np


def transfer_kernel(support, query):
    """Center each view using support only. Queries never influence other queries."""
    x = np.asarray(support, float)
    q = np.asarray(query, float)
    if (
        x.ndim != 3
        or x.shape[1:] != q.shape[1:]
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("incompatible inputs")

    def normalized(a):
        z = a - x.mean(0)
        z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-10)
        return z.reshape(len(z), -1) / np.sqrt(z.shape[1])

    a = normalized(x)
    b = normalized(q)
    return a @ a.T, b @ a.T


def read_codes(k, cross, labels, penalty):
    """Score a query using one or several compatible soft codebooks."""
    if penalty <= 0:
        raise ValueError("positive regularization required")
    k = np.asarray(k, float)
    lab = np.asarray(labels, float)
    if (
        k.shape != (len(lab), len(lab))
        or not np.allclose(lab.sum(-1), 1)
        or np.any(lab < 0)
    ):
        raise ValueError("invalid code table")
    alpha = np.linalg.solve(
        k + penalty * np.eye(len(k)), (lab - 1 / lab.shape[-1]).reshape(len(k), -1)
    )
    return (cross @ alpha).reshape(len(cross), *lab.shape[1:])
