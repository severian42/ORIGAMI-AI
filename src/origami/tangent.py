"""SVD-free tangential spectral concentration, on the Frobenius sphere."""


def polar_ns(w, iterations=5):
    """Classical cubic Newton-Schulz, ten matrix products at five rounds."""
    import torch

    if (
        w.ndim != 2
        or not w.is_floating_point()
        or not w.numel()
        or type(iterations) != int
        or iterations < 1
    ):
        raise ValueError("Expected a nonempty real matrix and positive iteration count")
    w = w if w.dtype == torch.float64 else w.float()
    flip = w.shape[0] > w.shape[1]
    x = (w.T if flip else w) / w.norm().clamp_min(1e-30)
    for _ in range(iterations):
        x = torch.addmm(x, x @ x.T, x, beta=1.5, alpha=-0.5)
    return x.T if flip else x


def retract(w, p, amount, reverse=False):
    """Remove radial motion, take a step, then normalize to the incoming matrix norm.
    The tangent length is capped by amount * norm(w).
    """
    import math, torch

    if not math.isfinite(amount) or amount < 0:
        raise ValueError("Expected a nonnegative finite step")
    norm = w.norm()
    unit = w / norm.clamp_min(1e-30)
    d = p - unit * (unit * p).sum()
    z = w + (amount if reverse else -amount) * norm * d / d.norm().clamp_min(
        0.05 * math.sqrt(min(w.shape))
    )
    return z * (norm / z.norm().clamp_min(1e-30))


def tangent_step_(w, amount, iterations=5, *, reverse=False):
    import torch

    with torch.no_grad():
        p = polar_ns(w, iterations)
        w.copy_(retract(w.to(p.dtype), p, amount, reverse))
