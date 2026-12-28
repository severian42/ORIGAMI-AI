"""One training schedule, independent of the mechanism used to allocate gradient weight."""

from __future__ import annotations

import math
import numpy as np

from ..learning.generative import divergence

POLICIES = ("balanced", "loss", "worst", "relational", "shuffled")


def priorities(ce, worst, margins, policy, guidance=None):
    """Detached weights in pair order. A shared output bias reduces the weaker margin."""
    c, w, g = (np.asarray(x, dtype=np.float64) for x in (ce, worst, margins))
    if (
        c.ndim != 1
        or len(c) < 4
        or len(c) % 2
        or w.shape != c.shape
        or g.shape != c.shape
        or not all(np.isfinite(x).all() for x in (c, w, g))
        or np.any(c < 0)
        or np.any(w < 0)
        or policy not in POLICIES
    ):
        raise ValueError("Invalid pair measurements or policy")
    pair = c.reshape(-1, 2).mean(1)
    a, b = g[::2], g[1::2]
    contrast = (a + b) / 2
    bias = (a - b) / 2
    weak = contrast - abs(bias)
    # The pair's decision token may have a large gap while a third token
    # or a later formatting token still wins. Preserve both sources of risk.
    risk = 1 / (1 + np.exp(np.clip(weak - 2, -60, 60)))
    suffix = -np.expm1(-w.reshape(-1, 2).max(1))
    scores = {"balanced": np.zeros_like(pair), "loss": -np.expm1(-pair)}
    scores["worst"] = suffix
    scores["relational"] = np.maximum(risk, suffix)
    scores["shuffled"] = np.roll(scores["relational"], 1)
    mass = 0.35 + scores[policy]
    if guidance is not None:
        mult = np.asarray(guidance["multiplier"], dtype=float)
        if (
            mult.shape != pair.shape
            or not np.isfinite(mult).all()
            or np.any(mult < 1)
            or np.any(mult > 4)
        ):
            raise ValueError("Invalid rehearsal multiplier")
        mass *= mult
    return dict(
        weight=(mass / mass.mean()).tolist(),
        contrast=contrast.tolist(),
        bias=bias.tolist(),
        weak=weak.tolist(),
        worst=w.tolist(),
        ce=c.tolist(),
    )


def update(net, rows, policy, optimizer, lr, *, guidance=None):
    """One AdamW update. Both backends use the same detached receiver measurements."""
    forks = divergence(rows)
    if net.backend == "mlx":
        import mlx.core as mx
        import mlx.nn as nn
        from ..evolve.apple import _adam, _fork

        def objective(values):
            net.fold.assign(values)
            z, y = net._forward(rows)
            losses = nn.losses.cross_entropy(z, mx.maximum(y, 0))
            losses = mx.where(y != -100, losses, 0.0)
            ce = losses.sum(1) / (y != -100).sum(1)
            a, b = _fork(z, rows)
            gaps = mx.stack([a, b], axis=1).reshape(-1)
            # Keep CPU callbacks outside the MLX autodiff graph.
            return ce, losses.max(1), gaps

        # Backpropagate a detached weight per pair.
        # Statistics are auxiliary outputs with zero cotangent.
        def loss(values):
            ce, worst, gaps = objective(values)
            paired = ce.reshape(-1, 2).mean(1)
            gap = mx.minimum(gaps[::2], gaps[1::2])
            risk = mx.sigmoid(2 - gap)
            signal = mx.maximum(risk, 1 - mx.exp(-worst.reshape(-1, 2).max(1)))
            weight = {
                "balanced": mx.zeros_like(paired),
                "loss": 1 - mx.exp(-paired),
                "worst": 1 - mx.exp(-worst.reshape(-1, 2).max(1)),
                "relational": signal,
                "shuffled": mx.roll(signal, 1, axis=0),
            }[policy] + 0.35
            cost = mx.array(0.0)
            if guidance is not None:
                weight = weight * mx.array(guidance["multiplier"])
                floor = mx.array(guidance["floor"])
                cost = guidance["strength"] * mx.mean(
                    mx.where(floor > 0, mx.maximum(0.0, floor - gaps), 0.0)
                )
            weight = mx.stop_gradient(weight / weight.mean())
            return (paired * weight).mean() + cost, (ce, worst, gaps, weight)

        params = net.fold.params
        try:
            (value, parts), grad = mx.value_and_grad(loss)(params)
            mx.eval(value, parts, grad)
            stats = priorities(*[np.asarray(x) for x in parts[:3]], policy, guidance)
            if not np.allclose(
                stats["weight"], np.asarray(parts[3]), rtol=2e-5, atol=1e-6
            ):
                raise ArithmeticError("Receiver priority mismatch")
        finally:
            net.fold.assign(params)
        net.fold.assign(_adam(params, grad, optimizer, lr))
        result = float(value.item())
    else:
        import torch
        import torch.nn.functional as F

        optimizer.zero_grad(set_to_none=True)
        z, y = net._forward(rows)
        per = F.cross_entropy(z.transpose(1, 2), y, reduction="none")
        ce = per.sum(1) / (y != -100).sum(1)
        with torch.no_grad():
            i, j, u, v = torch.tensor(forks, device=z.device).T
            gaps = torch.stack(
                (z[i, j, u] - z[i, j, v], z[i + 1, j, v] - z[i + 1, j, u]), dim=1
            ).flatten()
            stats = priorities(
                ce.detach().cpu().numpy(),
                per.max(1).values.cpu().numpy(),
                gaps.cpu().numpy(),
                policy,
                guidance,
            )
        value = (ce.view(-1, 2).mean(1) * ce.new_tensor(stats["weight"])).mean()
        if guidance is not None:
            signed = torch.stack(
                (z[i, j, u] - z[i, j, v], z[i + 1, j, v] - z[i + 1, j, u]), dim=1
            ).flatten()
            floor = signed.new_tensor(guidance["floor"])
            value = (
                value
                + guidance["strength"]
                * torch.where(floor > 0, (floor - signed).relu(), 0.0).mean()
            )
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            list(net.fold.params.values()), 1.0, error_if_nonfinite=True
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        result = float(value.item())
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite loss")
    net.work["updates"] += 1
    if guidance is not None:
        stats["guidance"] = guidance
    return dict(loss=result, **stats)
