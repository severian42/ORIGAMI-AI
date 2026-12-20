"""Probe-directed spectral regularization for small supervised models."""

from dataclasses import dataclass
import math


def relation_probe(n, observed, labels, queries):
    """Sparse form of row-transition overlap. Only form scores at requested pairs."""
    import numpy as np
    import torch
    from scipy.sparse import csr_matrix

    if (
        not 2 <= n <= 128
        or any(
            t.dtype != torch.int64
            or t.ndim != 1
            or t.device.type != "cpu"
            or not t.numel()
            for t in (observed, labels, queries)
        )
        or len(observed) != len(labels)
        or labels.min() < 0
        or labels.max() >= n
    ):
        raise ValueError("Expected CPU long vectors for two small categorical operands")
    all_ids = torch.cat([observed, queries])
    if (
        len(all_ids.unique()) != len(all_ids)
        or all_ids.min() < 0
        or all_ids.max() >= n * n
    ):
        raise ValueError("Training and probe pairs must be unique and disjoint")
    table = np.full((n, n), -1, dtype=np.int64)
    table.flat[observed.numpy()] = labels.numpy()
    a, b = np.divmod(queries.numpy(), n)

    def direction(t, i, j):
        # Each nonzero is an observed transition u->v for two rows sharing a column.
        r, s, c = np.nonzero(
            (t[:, None, :] >= 0)
            & (t[None, :, :] >= 0)
            & (~np.eye(n, dtype=bool)[:, :, None])
        )
        m = csr_matrix(
            (np.ones(len(r), np.float32), (r * n + s, t[r, c] * n + t[s, c])),
            shape=(n * n, n * n),
        )
        similar = m @ m.T
        similar.setdiag(0)
        similar.eliminate_zeros()
        inferred = (similar @ m).tocoo()
        # Join row (a,b), class (u,v) with observed b,j -> v
        by_label = np.zeros((n * n, n), np.float32)
        x, y = np.nonzero(t >= 0)
        by_label[x * n + t[x, y], y] = 1
        remap = csr_matrix(
            (
                inferred.data,
                (
                    (inferred.row // n) * n + inferred.col // n,
                    (inferred.row % n) * n + inferred.col % n,
                ),
            ),
            shape=m.shape,
        )
        return (remap @ by_label).reshape(n, n, n)[i, :, j]

    votes = torch.from_numpy(direction(table, a, b) + direction(table.T, b, a))
    best, idx = votes.max(1)
    coverage = best / votes.sum(1).clamp_min(1)
    return idx, coverage


@dataclass(frozen=True)
class SpectralRule:
    strength: float = 1.5
    every: int = 20
    steer: float = 1.0
    gamma: float = 0.65
    mode: str = "aligned"

    def __post_init__(self):
        if (
            self.mode
            not in ("aligned", "shuffle", "reverse", "tail", "radial", "nuclear")
            or not all(
                math.isfinite(x) and x >= 0
                for x in (self.strength, self.steer, self.gamma)
            )
            or self.gamma == 0
            or type(self.every) != int
            or self.every < 1
        ):
            raise ValueError("Invalid spectral rule")


def proposal(s, g, step, rule, rng=None):
    """Signed SVD coefficients. Preserve the tail proposal's Frobenius norm.
    g is the diagonal of U.T @ d(loss)/dW @ V. No division by spectral gaps.
    """
    import torch

    rms = s.square().mean().clamp_min(1e-12).sqrt()
    gate = 1 / (1 + (s / (rule.gamma * s.max().clamp_min(1e-6))) ** 4)
    base = (s - step * (2.5 * gate * s + 0.15 * rms)).clamp_min(0)
    if rule.mode == "tail":
        return base
    if rule.mode == "nuclear":
        return (s - step * rms).clamp_min(0)
    if rule.mode == "radial":
        return s * (base.norm() / s.norm().clamp_min(1e-12))
    # A first-order move tangent to the sphere through the tail proposal.
    if rule.mode == "shuffle":
        g = g[torch.randperm(len(s), generator=rng, device=s.device)]
    if rule.mode == "reverse":
        g = -g
    tangent = g - base * ((g @ base) / base.square().sum().clamp_min(1e-12))
    candidate = (
        base
        - rule.steer * (s - base).norm() * tangent / tangent.norm().clamp_min(1e-12)
    ).clamp_min(0)
    return candidate * (base.norm() / candidate.norm().clamp_min(1e-12))


class SpectralController:
    """Call after the optimizer update with the one-based training step.
    For a single learning rate. The probe loss is never passed to AdamW.
    """

    def __init__(self, model, rule, seed=0):
        import torch

        self.rule = rule
        self.params = [
            p
            for name, p in model.named_parameters()
            if p.requires_grad
            and p.ndim == 2
            and min(p.shape) >= 4
            and not any(x in name.lower() for x in ("pos", "bias", "norm", "ln"))
        ]
        if not self.params:
            raise ValueError("No target matrices")
        self.rng = torch.Generator(device=self.params[0].device).manual_seed(seed)
        self.released = False
        self.n = 0

    def after_step(self, step, lr, loss, probe_loss=None):
        import torch

        r = self.rule
        if step % r.every or not r.strength:
            return
        rate = (
            lr
            * r.every
            * r.strength
            * (0.05 if self.released else 1.0)
            / (1 + math.exp(max(-20, min(20, (loss - 0.25) / 0.08))))
        )
        if r.mode in ("tail", "nuclear", "radial"):
            grads = [None] * len(self.params)
        else:
            if probe_loss is None:
                raise ValueError("Need a callable returning the probe loss")
            with torch.enable_grad():
                grads = torch.autograd.grad(probe_loss(), self.params)
        with torch.no_grad():
            for p, grad in zip(self.params, grads):
                u, s, vh = torch.linalg.svd(p.float(), full_matrices=False)
                g = None if grad is None else ((u.T @ grad.float()) * vh).sum(1)
                new = proposal(s, g, rate, r, self.rng)
                p.copy_((u * new) @ vh)
        self.n += 1
