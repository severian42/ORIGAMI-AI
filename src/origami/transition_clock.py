"""Forecast action-dependent stable generalization on small paired-input tasks."""

import numpy as np


def agreement(n, ids, labels, left, right, readout):
    """Correlation of three induced edge kernels. Only observed pairs are used."""
    import torch

    if any(v.shape[0] != n or v.ndim != 2 for v in (left, right, readout)):
        raise ValueError("Wrong vocabulary")
    with torch.no_grad():
        a, b = ids // n, ids % n

        def kernel(w):
            z = torch.nn.functional.normalize(w - w.mean(0), dim=1)
            return z @ z.T

        ka, kb, ko = map(kernel, (left, right, readout))

        # Slice the observed relation by one coordinate. Compare dissimilarities
        # of the remaining two coordinates along each slice.
        def edges(g, i, j, k1, k2):
            table = torch.full((n, n), -1, dtype=torch.long, device=ids.device)
            table[g, i] = j
            if int((table >= 0).sum()) != len(g):
                raise ValueError("Expected a partial Latin table")
            r, s, u = torch.where(
                (table[:, :, None] >= 0)
                & (table[:, None, :] >= 0)
                & torch.triu(
                    torch.ones((n, n), device=ids.device, dtype=torch.bool), diagonal=1
                )
            )
            x = k1[s, u]
            y = k2[table[r, s], table[r, u]]
            if len(x) < 2:
                return 0.0
            x = x - x.mean()
            y = y - y.mean()
            return float((x @ y) / (x.norm() * y.norm()).clamp_min(1e-10))

        return [
            edges(a, b, labels, kb, ko),
            edges(b, a, labels, ka, ko),
            edges(labels, a, b, ka, kb),
        ]


def fit_clock(x, y, penalty=12.0):
    """Standardized multi-action ridge. Targets are ordered by action then endpoint."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or y.ndim != 3
        or len(x) != len(y)
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("Expected finite case-feature and case-action-metric arrays")
    mean = x.mean(0)
    sd = x.std(0).clip(min=1e-5)
    z = (x - mean) / sd
    coef = np.linalg.solve(
        z.T @ z + penalty * np.eye(x.shape[1]),
        z.T @ (y - y.mean(0)).reshape(len(y), -1),
    )
    return dict(
        mean=mean.tolist(), sd=sd.tolist(), coef=coef.tolist(), base=y.mean(0).tolist()
    )


def predict_clock(model, x):
    z = np.clip((np.asarray(x) - model["mean"]) / model["sd"], -3, 3)
    b = np.array(model["base"])
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("Invalid input")
    return (b + (z @ model["coef"]).reshape(b.shape)).clip(0.0, 1.0)
