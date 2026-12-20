"""Paid-evidence response geometry. Importing this module does not require Metal."""

import numpy as np


def contrasts(z):
    """Invertible coordinates. Last axis is paid, preview, row, column, grand."""
    e, p, r, c, g = np.moveaxis(z, -1, 0)
    return np.stack((e, e - p, p - r, p - c, p - r - c + g), axis=-1)


def mask_words(ids, lex, ban):
    """One slot per distinct eligible word. Slot zero is the incumbent."""
    allowed = (ids > 0) & (lex["group"][ids.clip(0)] > 0)
    allowed &= ~(ids[:, :, None] == ban[:, None]).any(2)
    allowed[:, 0] = True
    order = ids.argsort(1, kind="stable")
    sorted_ids = np.take_along_axis(ids, order, 1)
    duplicate = sorted_ids[:, 1:] == sorted_ids[:, :-1]
    allowed[np.arange(len(ids))[:, None], order[:, 1:]] &= ~duplicate
    return allowed


def pick(scores, valid):
    """Find the best challenger, preserving its signed advantage and ties."""
    if (
        scores.shape != valid.shape
        or not valid[:, 0].all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("expected finite scores and a valid incumbent")
    rows = np.arange(len(scores))
    s = np.where(valid, scores, -np.inf)
    j = s[:, 1:].argmax(1) + 1
    return j, s[rows, j] - s[:, 0]


def integrate(base, seed, board, row, valid, words, margin, threshold):
    """Commit only the best justified change when two requests target one item."""
    idx = np.ravel_multi_index((seed, board, row), base.shape)
    if np.isnan(margin).any() or not np.isfinite(threshold):
        raise ValueError("invalid forecast")
    best = np.full(base.size, -np.inf)
    candidate = (
        valid & (words > 0) & (words != base.ravel()[idx]) & (margin > threshold)
    )
    np.maximum.at(best, idx[candidate], margin[candidate])
    change = np.flatnonzero(candidate & (margin == best[idx]))
    chosen = change[np.unique(idx[change], return_index=True)[1]]
    out = base.copy()
    out.flat[idx[chosen]] = words[chosen]
    return out


def margin_edit(gradient, change, state, cap=0.08):
    """Minimum norm linearized margin step projected into a relative trust region."""
    g = np.asarray(gradient, dtype=float)
    norm2 = (g * g).sum(-1, keepdims=True)
    size = np.linalg.norm(state, axis=-1, keepdims=True)
    target = np.asarray(change)[..., None] / np.maximum(norm2, 1.0e-14)
    bound = cap * size / np.sqrt(np.maximum(norm2, 1.0e-14))
    return g * np.clip(target, -bound, bound)
