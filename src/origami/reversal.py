"""Test partial categorical transitions for consistency with self-inversion."""


def reversible(n, ids, labels):
    import torch

    if (
        type(n) is not int
        or not 3 <= n <= 32
        or len(ids) != len(labels)
        or not len(ids)
    ):
        raise ValueError("Expected small equal-length training vectors")
    if (
        ids.ndim != 1
        or labels.ndim != 1
        or len(ids.unique()) != len(ids)
        or ids.min() < 0
        or ids.max() >= n * n
        or labels.min() < 0
        or labels.max() >= n
    ):
        raise ValueError("Invalid pair IDs or labels")
    table = torch.zeros(n * n, n)
    table[ids, labels] = 1
    t = table.view(n, n, n)
    transitions = torch.einsum("aju,bjv->abuv", t, t)
    two = transitions @ transitions
    return not bool(two[..., ~torch.eye(n, dtype=torch.bool)].any())
