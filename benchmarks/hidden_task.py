"""Hidden task generator and a one-block last-token causal transformer."""

import torch
from torch import nn
import numpy as np

torch.set_num_threads(1)


def task(n, kind, fraction, seed):
    rng = np.random.default_rng(seed)
    a, b = [rng.permutation(n) for _ in range(2)]
    a = a[:, None]
    if kind == "sum":
        y = (a + b) % n
    elif kind == "xor":
        assert n & (n - 1) == 0
        y = a ^ b
    elif kind == "dihedral":
        assert n % 2 == 0
        m = n // 2
        y = (a + np.where(a < m, b, -b)) % m + ((a // m) ^ (b // m)) * m
    elif kind == "random":
        y = rng.permutation(np.repeat(np.arange(n), n)).reshape(n, n)
    else:
        raise ValueError(kind)
    y = torch.tensor(rng.permutation(n)[y].ravel())
    idx = torch.tensor(rng.permutation(n * n))
    f = round(fraction * n * n)
    return idx[:f], idx[f : f + n * 2], idx[f + n * 2 :], y


class TinyTransformer(nn.Module):
    """Last token from a pre-norm decoder block on [left, right, query].
    Disjoint position vocabularies. Cache projections across repeated tokens.
    """

    def __init__(self, n, width=48, heads=4):
        super().__init__()
        self.n, self.h, self.d = n, heads, width // heads
        self.embedding = nn.Parameter(torch.randn(2 * n + 1, width) * 0.2)
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, width * 2, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n, bias=False))

    def forward(self, ids):
        n, h, d = self.n, self.h, self.d
        z = self.norm(self.embedding)
        q = self.q(z[-1:]).view(h, d)
        k, v = self.kv(z).view(-1, 2, h, d).unbind(1)
        score = (k * q).sum(2) / d**0.5
        a, b = ids // n, ids % n + n
        probs = torch.stack(
            (score[a], score[b], score[-1].expand(len(ids), -1)), -1
        ).softmax(-1)
        l, r, s = probs.unsqueeze(-1).unbind(2)
        attn = l * v[a] + r * v[b] + s * v[-1]
        x = self.embedding[-1] + self.out(attn.flatten(1))
        return self.read(x + self.ff(x))
