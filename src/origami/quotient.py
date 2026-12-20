"""Exact orbit-averaged readout for a one-hidden-layer squared network."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CyclicReadout:
    """Centered scores indexed by a + slope*b. One table per retained line."""

    slopes: tuple
    tables: tuple
    offset: object

    def __call__(self, a, b):
        p = len(self.tables[0])
        logits = self.offset
        for c, table in zip(self.slopes, self.tables):
            logits = logits + table[(a + c * b) % p]
        return logits


def compile_readout(net, slopes):
    """Compile directly from linear/square/linear weights. No data access."""
    import torch
    import math
    from .grok_control import spectra

    with torch.no_grad():
        if len(net) != 3:
            raise ValueError("Expected linear, square, linear")
        w = net[0].weight
        p = w.shape[1] // 2
        slopes = tuple(slopes)
        if (
            not slopes
            or len(set(slopes)) != len(slopes)
            or any(not 0 < c < p or math.gcd(c, p) != 1 for c in slopes)
        ):
            raise ValueError("Use distinct nonzero invertible slopes")
        head = net[2].weight
        head = head - head.mean(0, keepdim=True)
        f = spectra(w)
        a = f[:, 0, 1:]
        b = torch.cat([f[:, 1, 1:], f[:, 1, 1:].flip(-1).conj()], 1)
        mean = w.reshape(len(w), 2, p).mean(-1).sum(1)
        if net[0].bias is not None:
            mean = mean + net[0].bias
        dc = mean.square() + w.reshape(len(w), 2, p).var(-1, unbiased=False).sum(1)
        offset = head @ dc
        if net[2].bias is not None:
            offset = offset + net[2].bias - net[2].bias.mean()
        tables = []
        k = torch.arange(1, p // 2 + 1, device=w.device)
        for slope in slopes:
            # Unitary 2-D transform: 2*U[k]*V[ck] is the mixed coefficient.
            # The inverse on one dimension needs one more 1/sqrt(p).
            mixed = (2 / math.sqrt(p)) * (
                head.to(f.dtype) @ (a * b[:, (slope * k) % p - 1])
            )
            coeff = torch.nn.functional.pad(mixed, (1, 0))
            tables.append(torch.fft.irfft(coeff, n=p, norm="ortho").T.contiguous())
        return CyclicReadout(slopes, tuple(tables), offset)


def permutation_labels(readout):
    """Find the best bijection of quotient residues to classes. Requires the demo extra."""
    import torch
    from scipy.optimize import linear_sum_assignment

    if len(readout.tables) != 1:
        raise ValueError("A bijection requires one cyclic line")
    scores = readout.tables[0]
    if scores.shape[0] != scores.shape[1]:
        raise ValueError("Expected one class per residue")
    _, labels = linear_sum_assignment(scores.detach().cpu().numpy(), maximize=True)
    return torch.as_tensor(labels, device=scores.device)
