"""NumPy deployment for the two G29 fitted advantage gates. No pickle loader."""

import numpy as np
from .adaptive_receiver import choose


def export_coefficients(model, bonus):
    layers = [model.base] + [head for pair in model.pairs for head in pair]
    coeff = dict(
        mean=model.mean,
        sd=model.sd,
        cut=model.cut,
        bonus=bonus,
        W=np.stack([l.coef_[0] for l in layers]),
        bias=np.array([l.intercept_[0] for l in layers]),
    )
    for i, (u, v) in enumerate(model.directions):
        coeff[f"u{i}"] = u
        coeff[f"v{i}"] = v
    return coeff


def route(params, x, proposals=None):
    """Pass only frozen measurements for prospective decisions. In post mode,
    pool predicted correctness for proposals that produce the identical token.
    """
    z = np.clip((x - params["mean"]) / params["sd"], -8.0, 8.0)
    k = int(params["cut"])
    extra = []
    for i in range(2):
        if f"u{i}" in params:
            a = z[:, :k] @ params[f"u{i}"]
            b = z[:, k:] @ params[f"v{i}"]
            extra.append(np.clip(a * b, -6.0, 6.0))
    logits = np.column_stack([z] + extra) @ params["W"].T + params["bias"]
    b, p, q, r, s = (1.0 / (1.0 + np.exp(-np.clip(logits, -700, 700)))).T
    v = np.stack([b + p * (2 * q - 1), b + r * (2 * s - 1), b], 1).clip(0.0, 1.0)
    if proposals is not None:
        eq = proposals[:, :3, None] == proposals[:, None, :3]
        v = (eq * v[:, None, :]).sum(2) / eq.sum(2)
    scores = v.copy()
    scores[:, 2] += float(params["bonus"])
    return v, choose(scores)
