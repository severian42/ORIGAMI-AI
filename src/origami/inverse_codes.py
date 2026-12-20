"""Small anonymous codebooks. No intent IDs or clean source labels at fit time."""

import itertools
from dataclasses import dataclass
import numpy as np


def softmax(x, axis=-1):
    a = np.exp(x - x.max(axis, keepdims=True))
    return a / a.sum(axis, keepdims=True)


def gram(features):
    """Cosine kernel, separately centered for each prompt representation."""
    x = np.asarray(features, float)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite examples x views x features")
    x = x - x.mean(0)
    x /= np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1.0e-12)
    return np.stack([v @ v.T for v in x.transpose(1, 0, 2)])


def extension(k, support, reg):
    return np.linalg.solve(
        k[np.ix_(support, support)] + reg * np.eye(len(support)), k[support]
    ).T


def semantic(k, n, anchors, reg=0.3):
    """Kernel ridge plus graph propagation on the same embeddings."""
    h = np.asarray(anchors, float)
    ids = np.arange(n, len(k))
    if len(ids) != len(h) or reg <= 0:
        raise ValueError("support mismatch")
    score = extension(k, ids, reg)[:n] @ (h - 1 / h.shape[1])
    return score


def matching(score, observed, c):
    """Unrestricted per-symbol agreement and a maximum-weight bijection."""
    table = np.eye(c)[observed].T @ score
    perms = np.array(list(itertools.permutations(range(c))))
    idx = table[np.arange(c), perms].sum(1).argmax()
    return table.argmax(1)[observed], perms[idx][observed]


@dataclass
class Reconstruction:
    targets: np.ndarray
    evidence: np.ndarray
    posterior: np.ndarray
    maps: np.ndarray
    collision: float
    entropy: float


def inverse(
    semantic_probability, observed, *, noise=0.15, temperature=1.0, collision_prior=0.25
):
    """Infer source emission maps from destination probabilities.

    For each map integrate out each unknown class. Leave the item's own
    emission out of the map weight before using it to reconstruct that item.
    This is exact under the specified independent categorical model conditional
    on the given semantic probabilities. They may themselves be approximate.
    """
    x = np.asarray(semantic_probability, float)
    y = np.asarray(observed)
    if (
        x.ndim != 2
        or x.shape[1] not in (2, 3, 4)
        or not len(x)
        or not np.isfinite(x).all()
        or np.any(x < 0)
        or not np.allclose(x.sum(1), 1)
    ):
        raise ValueError("invalid class probabilities")
    n, c = x.shape
    if y.shape != (n,) or y.dtype.kind not in "iu" or not np.all((y >= 0) & (y < c)):
        raise ValueError("invalid symbols")
    if not (0 < noise < 1 and temperature > 0 and 0 <= collision_prior <= 1):
        raise ValueError("invalid channel settings")
    maps = np.array(list(itertools.product(range(c), repeat=c)))
    merge = np.array([len(set(row)) < c for row in maps])
    prior = np.where(
        merge, collision_prior / merge.sum(), (1 - collision_prior) / (~merge).sum()
    )
    logp = np.full(len(maps), -np.inf)
    np.log(prior, out=logp, where=prior > 0)
    likelihood = np.where(
        maps[:, None, :] == y[None, :, None], 1 - noise, noise / (c - 1)
    )
    terms = np.log((x[None] * likelihood).sum(2)) / temperature
    scores = logp + terms.sum(1)
    weights = softmax(scores)
    loo = softmax(scores[:, None] - terms, axis=0)
    evidence = (loo[:, :, None] * likelihood).sum(0)
    post = evidence * x
    post /= post.sum(1, keepdims=True)
    return Reconstruction(
        post,
        evidence,
        weights,
        maps,
        float(weights[merge].sum()),
        float(-weights @ np.log(np.maximum(weights, 1e-100))),
    )


def stable_targets(
    views,
    anchor_labels,
    observed,
    *,
    scale=9.0,
    noise=0.15,
    temperature=1.0,
    collision_prior=0.25,
    robust=True,
    wrong=False
):
    """Combine inverse labels with semantic evidence under anchor deletion."""
    n = len(observed)
    a = np.eye(3)[anchor_labels]
    k = views.mean(0)

    def decode(keep):
        sel = np.r_[np.arange(n), n + keep]
        logits = semantic(k[np.ix_(sel, sel)], n, a[keep])
        prob = softmax(logits * scale)
        z = inverse(
            prob,
            observed,
            noise=noise,
            temperature=temperature,
            collision_prior=collision_prior,
        )
        return prob, z

    ids = np.arange(len(a))
    p, r = decode(ids)
    votes = [r.targets]
    if robust:
        for j in ids:
            votes.append(decode(ids[ids != j])[1].targets)
    vote = np.stack(votes)
    agreement = (vote.argmax(2) == r.targets.argmax(1)).mean(0)
    mean = vote.mean(0)
    # Weaken the emission when the decoded label contradicts the anchor subsets.
    out = agreement[:, None] * mean + (1 - agreement[:, None]) * p
    stats = np.array(
        [
            r.entropy,
            r.collision,
            agreement.mean(),
            mean.max(1).mean(),
            (p.argmax(1) == r.targets.argmax(1)).mean(),
            np.mean(abs(mean - p)),
        ]
    )
    if wrong:
        out = np.roll(out, 1, axis=1)
    return out, stats
