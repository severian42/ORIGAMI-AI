"""Find small reproducible binary partitions of simultaneous observations."""

from itertools import combinations
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=3)
def _tables(width):
    """All binary partitions up to complement, excluding unused arguments."""
    n = 1 << width
    x = np.arange(n)
    rows = np.arange(2, 1 << n, 2)
    t = (rows[:, None] >> x) & 1
    keep = np.ones(len(rows), dtype=bool)
    for j in range(width):
        keep &= np.any(t != t[:, x ^ (1 << j)], axis=1)
    return t[keep].astype(float)


def _spectral(counts):
    """Conventional repeat-pair normalized association on observed tuples."""
    joint = counts.transpose(0, 2, 1) @ counts
    marginal = counts.sum(1)
    j = np.arange(joint.shape[-1])
    joint[:, j, j] -= marginal
    d = np.sqrt(np.maximum(joint.sum(2), 1))
    # Remove the known constant direction explicitly. A perfect partition
    # makes the top two eigenvalues equal, so simply taking column -2 can
    # pick either connected component with an arbitrary sign.
    independent = marginal[:, :, None] * marginal[:, None, :]
    independent *= (counts.sum(2)[0, 0] - 1) / marginal.sum(1)[:, None, None]
    _, vec = np.linalg.eigh((joint - independent) / d[:, None, :] / d[:, :, None])
    labels = (vec[:, :, -1] >= 0).astype(int)
    return (labels ^ labels[:, :1])[:, None, :].astype(float)


def _stats(means, repeats):
    # Input shape (group, history, partition). Unbiased within-history
    # disagreement of two distinct repeats vs distinct-history disagreement.
    within = (2 * repeats / (repeats - 1)) * (means * (1 - means)).mean(axis=1)
    n = means.shape[1]
    total = means.sum(1)
    across = 2 * (total * (n - total) - (means * (1 - means)).sum(1)) / (n * (n - 1))
    return within, across


def _candidates(readings, width, policy, train):
    n, repeats, channels = readings.shape
    sets = np.array(list(combinations(range(channels), width)))
    x = np.einsum("hrgw,w->ghr", readings[:, :, sets], 1 << np.arange(width))
    onehot = np.eye(1 << width)[x].sum(axis=2)
    if policy == "spectral":
        masks = _spectral(onehot[:, :train])
    elif policy == "parity":
        bits = [bin(i).count("1") % 2 for i in range(1 << width)]
        masks = np.broadcast_to(np.array(bits, float), (len(sets), 1, len(bits)))
    else:
        t = _tables(width)
        masks = np.broadcast_to(t, (len(sets), *t.shape))
    means = (onehot @ masks.transpose(0, 2, 1)) / repeats
    ai, ao = _stats(means[:, :train, :], repeats)
    bi, bo = _stats(means[:, train:, :], repeats)
    # Confirmation is separate from estimating the tables. It participates in
    # selection, so it must not be counted as independent verification.
    keep = (
        (ao - ai >= 0.115)
        & (bo - bi >= 0.08)
        & (ai <= 0.18)
        & (bi <= 0.21)
        & (ai <= 0.5 * ao)
        & (bi <= 0.6 * bo)
    )
    for g, j in zip(*np.where(keep)):
        stable = float((ai[g, j] * train + bi[g, j] * (n - train)) / n)
        majority = means[g, :, j] > 0.5
        ports = sets[g].tolist()
        table = masks[g, j].astype(int).tolist()
        yield (
            dict(
                indices=ports,
                table=table,
                order=width,
                within=stable,
                across=float((ao[g, j] + bo[g, j]) / 2),
                train_gap=float(ao[g, j] - ai[g, j]),
                confirmation_gap=float(bo[g, j] - bi[g, j]),
            ),
            majority,
        )


def select(readings, prices, max_order, train, policy):
    """Select complementary, reproducible distinctions by marginal coverage."""
    candidates = []
    counts = []
    for width in range(1, min(max_order, len(prices)) + 1):
        start = len(candidates)
        candidates.extend(_candidates(readings, width, policy, train))
        counts.append(len(candidates) - start)
    if not candidates:
        return [], counts
    # Prefer the most reproducible contrast for each distinct observed partition.
    dedup = {}

    def expense(rule, used):
        return sum(prices[i] for i in rule["indices"] if i not in used)

    for rule, bits in candidates:
        key = np.packbits(bits ^ bits[0]).tobytes()
        rank = (
            rule["within"],
            expense(rule, set()) if policy != "unpriced" else 0,
            rule["order"],
        )
        if key not in dedup or rank < dedup[key][0]:
            dedup[key] = rank, rule, bits
    arms = sorted(dedup.values(), key=lambda arm: arm[0])
    if not arms:
        return [], counts
    # A noisy approximation to a stable bit should not invent extra states.
    floor = arms[0][1]["within"]
    available = [
        (r, bits) for _, r, bits in arms if r["within"] <= max(0.065, floor + 0.065)
    ]
    chosen = []
    used = set()
    equal = np.ones((len(readings), len(readings)), bool)
    for _ in range(5):
        best = None
        for i, (r, bits) in enumerate(available):
            split = equal & (bits[:, None] != bits[None, :])
            gain = float(split.sum() / max(1, equal.sum() - len(bits)))
            if gain < max(0.13, 1.7 * r["within"]):
                continue
            price = expense(r, used) if policy != "unpriced" else 0
            score = (
                gain * (1 - r["within"]) ** 6 / (1 + 0.055 * price + 0.02 * r["order"])
            )
            if best is None or score > best[0]:
                best = score, i, split, gain
        if best is None:
            break
        _, idx, split, gain = best
        rule, _ = available.pop(idx)
        chosen.append(dict(rule, separated=gain))
        used.update(rule["indices"])
        equal &= ~split
    return chosen, counts


def decode(rules, row):
    """Bit j of the tuple index corresponds to the j-th listed channel."""
    return tuple(
        r["table"][sum(row[i] << j for j, i in enumerate(r["indices"]))] for r in rules
    )
