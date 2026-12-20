"""Infer repeated changes between rows of a partially observed categorical table.
No rule, token ordering, operation names or generator parameters are used.
"""


def _votes(t):
    import torch

    # E[ab,uv] counts shared columns mapping a->b and u->v.
    n = t.size(0)
    e = torch.einsum("aju,bjv->abuv", t, t)
    i = torch.arange(n)
    e[i, i] = 0
    m = e.reshape(n * n, n * n)
    similarity = m @ m.T
    similarity.fill_diagonal_(0)
    # Omit direct evidence. Only peers with shared transitions vote.
    inferred = (similarity @ m).reshape_as(e)
    return torch.einsum("abuv,bjv->aju", inferred, t), m, similarity


def discover(table):
    """[n,n,C] nonnegative CPU masses (C=n). Zero vectors mean missing data."""
    import torch

    if table.ndim != 3 or len(set(table.shape)) != 1 or table.size(0) < 3:
        raise ValueError("Expected a cubic table with one vocabulary per axis")
    if not torch.isfinite(table).all() or table.min() < 0:
        raise ValueError("Invalid evidence")
    with torch.no_grad():
        v, m, s = _votes(table.float())
        w, _, _ = _votes(table.transpose(0, 1).float())
        scores = v + w.transpose(0, 1)
        return scores, s


def from_rows(n, ids, labels):
    import torch

    if (
        ids.shape != labels.shape
        or ids.ndim != 1
        or len(ids.unique()) != len(ids)
        or not len(ids)
    ):
        raise ValueError("Expected nonempty unique row IDs and one label per pair")
    if min(ids) < 0 or max(ids) >= n * n or labels.min() < 0 or labels.max() >= n:
        raise ValueError("Rows or labels outside vocabulary")
    table = torch.zeros(n * n, n)
    table[ids, labels] = 1
    return discover(table.view(n, n, n))


def from_logits(logits, threshold=0.9):
    """Use only predictions on a complete synthetic grid of token pairs."""
    import torch

    n = logits.size(-1)
    if logits.shape != (n * n, n) or not 0 <= threshold <= 1:
        raise ValueError("Invalid logits or confidence threshold")
    with torch.no_grad():
        conf, labels = logits.softmax(1).max(1)
        mass = torch.nn.functional.one_hot(labels, n) * (conf >= threshold)[:, None]
        return discover(mass.reshape(n, n, n))


def contrast(n, ids, labels):
    """A simple collision baseline. Prefer labels not yet seen in the row or column."""
    import torch

    t = torch.zeros(n * n, n)
    t[ids, labels] = 1
    t = t.view(n, n, n)
    return -(t.sum(1)[:, None, :] + t.sum(0)[None, :, :])


def peer(n, ids, labels):
    """Alternative: just share transitions among row pairs with any match."""
    import torch

    t = torch.zeros(n * n, n)
    t[ids, labels] = 1
    t = t.view(n, n, n)
    _, m, s = _votes(t)
    return torch.einsum("abuv,bjv->aju", ((s > 0).float() @ m).view(n, n, n, n), t)


def power_features(n, ids, labels):
    """Comparisons depend on names only through equality. No operation metadata."""
    import torch

    table = torch.zeros(n * n, n)
    table[ids, labels] = 1
    _, m, s = _votes(table.view(n, n, n))
    rows = torch.arange(n * n)
    inv = rows.view(n, n).T.flatten()
    return [
        float(s.square().sum() / s.sum().clamp_min(1)),
        float((s[rows, inv] > 0).float().mean()),
        float((m * m[:, inv]).sum() / m.sum().clamp_min(1)),
    ]
