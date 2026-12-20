"""Exact eight-view response measurements. No fitted reliability interpretation."""

import numpy as np


def binding_stability(measurement):
    """Report robustness to the measured transformations only."""
    if measurement.get("status", "ok") != "ok":
        return {"status": "unresolved"}
    h = np.asarray(measurement["coefficients"], dtype=float)
    if h.shape != (2, 2, 2) or not np.isfinite(h).all():
        raise ValueError("Expected a finite 2 x 2 x 2 response spectrum")
    weights = np.array([[1, 1], [1, -1]])
    m = np.einsum("ai,bj,ck,abc->ijk", weights, weights, weights, h)
    d = float(h[1, 1, 0])
    pattern = np.array([1.0, -1.0])
    aligned = m * np.sign(d) * pattern[:, None, None] * pattern[None, :, None]
    rest = h.copy()
    rest[1, 1, 0] = 0.0
    s = float(np.sum(rest * rest))
    denom = d * d + s
    return dict(
        status="ok",
        consistent=bool(aligned.min() > 0),
        worst_margin=float(aligned.min()),
        sufficient_margin=float(abs(d) - np.abs(rest).sum()),
        signal_fraction=float(d * d / denom) if denom else 0.0,
        effect_index=int(d < 0) if d else None,
        violations=int((aligned <= 0).sum()),
    )
