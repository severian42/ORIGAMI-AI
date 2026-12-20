"""A global sign bound for the classical cubic polar iteration."""

import math
from .tangent import polar_ns


def bounded_step_(w, amount, iterations=5):
    """Retract with an upper bound on per-mode shrinkage, without decomposing W."""
    import torch

    if not math.isfinite(amount) or amount < 0:
        raise ValueError("Invalid amount")
    with torch.no_grad():
        p = polar_ns(w, iterations)
        x = w.to(p.dtype)
        s = x.norm()
        u = x / s.clamp_min(1e-30)
        c = (p * u).sum()
        d = p - c * u
        length = d.norm().clamp_min(0.05 * math.sqrt(min(w.shape)))
        rate = torch.minimum(
            amount / length, 0.95 / (1.5**iterations - c).clamp_min(1.0e-6)
        )
        z = x - rate * s * d
        w.copy_(z * (s / z.norm().clamp_min(1e-30)))
