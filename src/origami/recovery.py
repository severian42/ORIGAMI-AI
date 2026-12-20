"""Infer a cyclic invariance from squared-MLP weights without a data query."""

import math


def recover_symmetry(first_weight, readout, *, incoherent=False):
    """Score candidate cyclic slopes by mixed Fourier energy in centered logits.

    Only applies to two equally sized one-hot inputs, an elementwise square
    and a linear head. Biases drop out of every mixed non-DC coefficient.
    """
    import torch
    from .grok_control import spectra

    with torch.no_grad():
        f = spectra(first_weight)
        p = first_weight.shape[1] // 2
        if readout.ndim != 2 or readout.shape[1] != len(f) or readout.shape[0] < 2:
            raise ValueError("Expected a linear head over the squared features")
        head = readout - readout.mean(dim=0, keepdim=True)
        if incoherent:
            # Both signs have the same power for real first-layer inputs.
            power = f[:, :, 1:].abs().square()
            energy = (power[:, 0] * head.square().sum(0)[:, None]).T @ power[:, 1]
            candidates = [c for c in range(1, p // 2 + 1) if math.gcd(c, p) == 1]
        else:
            a = f[:, 0, 1:]
            b = torch.cat([f[:, 1, 1:], f[:, 1, 1:].flip(-1).conj()], dim=1)
            mixed = (a[:, :, None] * b[:, None, :]).flatten(1)
            energy = (
                (head.to(mixed.dtype) @ mixed)
                .abs()
                .square()
                .sum(0)
                .reshape(p // 2, p - 1)
            )
            candidates = [c for c in range(1, p) if math.gcd(c, p) == 1]
        k = torch.arange(1, p // 2 + 1, device=f.device)
        j = (torch.tensor(candidates, device=f.device)[:, None] * k) % p
        if incoherent:
            j = torch.minimum(j, p - j)
        scores = energy[k - 1, j - 1].sum(1)
        total = scores.sum()
        if not torch.isfinite(total) or total <= 0:
            raise ValueError("No usable mixed energy")
        scores = (scores / total).cpu().tolist()
        best = max(range(len(scores)), key=scores.__getitem__)
        slope = candidates[best]
        pairing = tuple(
            min((i * slope) % p, (-i * slope) % p) - 1 for i in range(1, p // 2 + 1)
        )
        return dict(
            slope=slope,
            pairing=pairing,
            share=scores[best],
            scores=scores,
            candidates=candidates,
        )
