"""Affine recovery of labeled response profiles with a small number of calibration panels."""

import numpy as np


def gains(loss):
    """First coordinate is the frozen reference. Remove the panel's additive offset."""
    loss = np.asarray(loss, dtype=float)
    if loss.ndim < 1 or loss.shape[-1] < 2 or not np.isfinite(loss).all():
        raise ValueError("expected finite baseline and response losses")
    return loss[..., :1] - loss[..., 1:]


def operator(x, y, penalty):
    """Return intercept and weights. Leading axis indexes panels, optional axis indexes designs."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim not in (2, 3)
        or y.ndim != 2
        or len(y) != len(x)
        or len(x) < 2
        or not x.shape[-1]
        or not y.shape[1]
        or not np.isfinite(penalty)
        or penalty < 0
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid calibration")
    xc = (x - x.mean(0)).swapaxes(0, -2)
    yc = y - y.mean(0)
    if penalty == 0:
        weight = np.linalg.pinv(xc, rcond=1.0e-10) @ yc
    else:
        k = xc @ xc.swapaxes(-1, -2)
        scale = np.trace(k, axis1=-2, axis2=-1) / len(y)
        scale = np.where(scale > 0, scale, 1.0)
        weight = xc.swapaxes(-1, -2) @ np.linalg.solve(
            k + penalty * scale[..., None, None] * np.eye(len(y)),
            np.broadcast_to(yc, (*k.shape[:-2], *yc.shape)),
        )
    bias = y.mean(0) - (x.mean(0)[..., None, :] @ weight).squeeze(-2)
    return bias, weight


def predict(observed, bias, weight):
    return bias + (np.asarray(observed)[..., None, :] @ weight).squeeze(-2)


def invisible(x, y):
    """Worst undetected target motion per unit centered panel-coefficient norm."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = x - x.mean(0), y - y.mean(0)
    gap = b - a @ (np.linalg.pinv(a, rcond=1.0e-10) @ b)
    return float(np.linalg.norm(gap, 2))
