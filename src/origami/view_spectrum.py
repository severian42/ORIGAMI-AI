"""Two-view leave-one-out supervision and product-preserving LoRA balancing."""

import numpy as np


def neighbors(h, labels, k=12):
    """Class frequencies among other articles, separately for each view.
    The observed labels may be noisy. No target or evaluation features are used.
    """
    x = np.asarray(h, dtype="f")
    y = np.asarray(labels)
    if (
        x.ndim != 3
        or x.shape[1] != 2
        or not np.isfinite(x).all()
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or np.any((y < 0) | (y >= 4))
        or not 1 <= k < len(x)
    ):
        raise ValueError("expected N x 2 x D and N four-way labels")
    dist = []
    for a in x.transpose(1, 0, 2):
        z = a - a.mean(axis=0)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        sim = z @ z.T
        np.fill_diagonal(sim, -np.inf)
        idx = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        dist.append((np.eye(4)[y[idx]].sum(1) + 0.5) / (k + 2))
    return np.stack(dist, axis=1)


def targets(votes, y, kind="joint", trust=0.75, seed=0):
    """Compose noisy-label evidence under a symmetric four-class channel."""
    votes = np.asarray(votes, dtype=float)
    y = np.asarray(y)
    if (
        votes.shape != (len(y), 2, 4)
        or not np.isfinite(votes).all()
        or np.any(votes <= 0)
        or not 0.25 <= trust <= 1
        or y.dtype.kind not in "iu"
        or y.ndim != 1
        or np.any((y < 0) | (y >= 4))
    ):
        raise ValueError("invalid evidence")
    p, q = votes[:, 0], votes[:, 1]
    if kind == "perm":
        q = q[np.random.default_rng(seed).permutation(len(y))]
    if kind in ("joint", "perm"):
        prior = p * q
    elif kind == "mean":
        prior = (p + q) / 2
    elif kind == "sharp":
        prior = ((p + q) / 2) ** 2
    elif kind == "single":
        prior = q**2
    else:
        raise ValueError(kind)
    lik = np.where(y[:, None] == np.arange(4), trust, (1 - trust) / 3)
    post = lik * prior
    return (post / post.sum(1, keepdims=True)).astype("f")


def rebalance(aa, bb, align=True):
    """For positive Gram matrices return P,Q with AP and QB balanced.
    Orthogonal Procrustes selects the closest balanced factors to the input.
    """
    aa, bb = [np.asarray(x, dtype=float) for x in (aa, bb)]
    if (
        aa.ndim != 3
        or aa.shape != bb.shape
        or aa.shape[1] != aa.shape[2]
        or not np.isfinite([aa, bb]).all()
    ):
        raise ValueError("expected finite batched Gram matrices")
    T = lambda a: a.swapaxes(1, 2)
    R = T(np.linalg.cholesky(aa))
    C = R @ bb @ T(R)
    ev, U = np.linalg.eigh((C + T(C)) / 2)
    U = U[:, :, ::-1]
    # Tiny null modes retain a finite factor transform.
    scale = np.maximum(ev[:, ::-1], np.maximum(ev[:, -1:] * 1e-12, 1e-32)) ** 0.25
    P = np.linalg.solve(R, U) * scale[:, None, :]
    Q = (T(U) @ R) / scale[:, :, None]
    if align:
        u, _, v = np.linalg.svd(T(P) @ aa + Q @ bb)
        rot = u @ v
        P, Q = P @ rot, T(rot) @ Q
    return P, Q
