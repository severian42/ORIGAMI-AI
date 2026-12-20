"""Experimental local relational supervision for categorical distributions.
CPU float32. Arguments are training embeddings, fine anchors and weak observations.
The final classifier never sees the weak observations at inference.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Transport:
    inverse_temperature: float = 30.0
    cue_power: float = 1.0
    strength: float = 0.65
    neighbors: int = 12
    floor: float = 0.02


def normalize(x):
    return x / x.sum(-1, keepdim=True).clamp_min(1e-20)


def tangent(source, destination):
    """Sphere logarithm for positive square roots of probabilities."""
    import torch

    dot = (source * destination).sum(-1, keepdim=True).clamp(0, 1)
    d = destination - dot * source
    length = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    return d * (torch.atan2(length, dot) / length.clamp_min(1e-12))


def parallel(source, receiver, delta):
    """Isometric parallel transport on the shorter great circle."""
    return delta - (source + receiver) * (
        (delta * receiver).sum(-1, keepdim=True)
        / (1 + (source * receiver).sum(-1, keepdim=True))
    )


def retract(receiver, delta):
    """Exponential map followed by positive-orthant clipping and normalization."""
    import torch

    length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    out = receiver * torch.cos(length) + delta * torch.sinc(length / torch.pi)
    return normalize(out.clamp_min(0).square())


def move(prior, local, indices, weights, mode, strength, order=None):
    """Move evidence from other examples, excluding each receiver's own evidence."""
    import torch

    def average(x):
        return (x * weights.unsqueeze(-1)).sum(1)

    if mode == "diffuse":
        return (1 - strength) * prior + strength * average(local[indices])
    if mode == "flat":
        return normalize(
            (prior + strength * average((local - prior)[indices])).clamp_min(0)
        )
    if mode not in ("sphere", "project", "reverse", "shuffle", "rewire"):
        raise ValueError("Unknown geometry")
    if mode == "rewire":
        # Rotate peers, skipping the receiver with a bijection on its complement.
        n = len(prior)
        row = torch.arange(n)[:, None]
        other = (indices - (indices > row).long() + n // 2) % (n - 1)
        indices = other + (other >= row).long()
    u = prior.sqrt()
    v = local.sqrt()
    src = u[indices]
    dst = u[:, None, :]
    d = tangent(u, v)
    if mode == "shuffle":
        if order is None:
            raise ValueError("Expected permutation of senders")
        src = u[order[indices]]
        d = d[order]
    if mode == "project":
        d = d[indices]
        d = d - dst * (dst * d).sum(-1, keepdim=True)
    else:
        d = parallel(src, dst, d[indices])
    return retract(u, (-1 if mode == "reverse" else 1) * strength * average(d))


def _validate(a, y, x, z, channel, cfg):
    import torch, math

    if not (
        0 <= cfg.strength <= 1
        and 0 < cfg.floor < 1
        and cfg.cue_power >= 0
        and cfg.inverse_temperature > 0
        and type(cfg.neighbors) is int
        and cfg.neighbors >= 1
    ) or not all(math.isfinite(v) for v in vars(cfg).values()):
        raise ValueError("Invalid transport settings")
    for t in (a, y, x, z, channel):
        if (
            t.ndim != 2
            or min(t.shape) < 1
            or not t.is_floating_point()
            or t.device.type != "cpu"
            or t.dtype != a.dtype
            or not torch.isfinite(t).all()
        ):
            raise ValueError("Supply finite CPU matrices of the same floating dtype")
    if (
        len(x) < 2
        or len(a) != len(y)
        or len(x) != len(z)
        or a.shape[1] != x.shape[1]
        or channel.shape != (y.shape[1], z.shape[1])
    ):
        raise ValueError("Inconsistent shapes")
    for q in [y, z, channel]:
        if q.min() < 0 or (q.sum(1) - 1).abs().max() > 1e-4:
            raise ValueError("Expected probability rows")


def supervise(
    anchors, targets, pool, cues, channel, *, mode="sphere", cfg=Transport(), seed=0
):
    """Return soft targets for a separate, weakly labeled pool.
    channel[y,c] estimates the probability of observing cue c given class y.
    For a multi-cue observation, use the weighted mean of its log likelihoods.
    This small-batch reference builds a dense neighbor matrix.
    """
    import torch
    from torch.nn.functional import normalize as unit

    with torch.no_grad():
        _validate(anchors, targets, pool, cues, channel, cfg)
        x = unit(pool)
        s = (cfg.inverse_temperature * (x @ unit(anchors).T)).softmax(1)
        prior = (1 - cfg.floor) * (s @ targets) + cfg.floor * (
            0.9 * targets.mean(0) + 0.1 / targets.shape[1]
        )
        if mode == "self":
            return prior
        evidence = cfg.cue_power * (cues @ channel.clamp_min(1e-6).log().T)

        def update(p):
            return (p.clamp_min(1e-9).log() + evidence).softmax(1)

        local = update(prior)
        if mode == "local":
            return local
        sim = x @ x.T
        sim.fill_diagonal_(-torch.inf)
        vals, idx = sim.topk(min(len(x) - 1, cfg.neighbors), dim=-1)
        weights = (cfg.inverse_temperature * vals).softmax(1)
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
        moved = move(prior, local, idx, weights, mode, cfg.strength, order)
        return update((1 - cfg.floor) * moved + cfg.floor * prior)
