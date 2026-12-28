"""Choose a private document expansion from a public 4 by 4 LFM3 preview.
No answer token, private representation, or future suffix is an inference input.
"""

import numpy as np
from .language_memory import MATCH, match


def center(z):
    return (
        z
        - z.mean(1, keepdims=True)
        - z.mean(2, keepdims=True)
        + z.mean((1, 2), keepdims=True)
    )


def cube(s):
    """Columns for four readings of each edge. Last column in contrast form is the mixed term."""
    return np.stack(
        np.broadcast_arrays(
            s,
            s.mean(2, keepdims=True),
            s.mean(1, keepdims=True),
            s.mean((1, 2), keepdims=True),
        ),
        axis=-1,
    )


def contrast(x):
    a, b, c, d = np.moveaxis(x, -1, 0)
    return np.stack([a, a - b, a - c, a - b - c + d], -1)


def public_features(
    ll, lex, h, heads, docs, edge, edge_conf, incumbent, confidence, p, local
):
    shape = ll.shape
    if shape[1:] != (4, 4) or h.shape[:3] != shape or not np.isfinite(h).all():
        raise ValueError("expected complete finite quartets")
    n = len(ll)
    cat = lambda *parts: np.concatenate(
        [np.broadcast_to(a, (*shape, *a.shape[3:])).reshape(*shape, -1) for a in parts],
        -1,
    ).astype("f")
    lengths = (heads >= 0).sum(-1)[:, :, None]
    if docs.shape != (n, 4, 6):
        raise ValueError("six public tokens per preview")
    if heads.shape != (n, 4, 9):
        raise ValueError("nine prefix slots padded with -1")
    shared = (heads[:, :, None, :, None] == docs[:, None, :, None, :]).any(-1)
    overlap = shared.sum(-1)
    same = (incumbent[:, :, None, None] == docs[:, None]).any(-1)
    prior = edge == incumbent[:, :, None]
    vote = (edge[:, :, :, None] == edge[:, :, None, :]).sum(-1)
    repeats = (edge[:, :, None, :] == edge[:, None, :, :]).sum(2)
    edge_in = (edge[:, :, :, None] == docs[:, None]).any(-1)
    us = h / np.maximum(1e-7, np.linalg.norm(h, axis=3, keepdims=True))
    dispersion = np.linalg.norm(us - us.mean(2, keepdims=True), axis=-1)
    energy = np.linalg.norm(center(us), axis=-1)
    z = cat(
        ll,
        ll / lengths,
        lex,
        overlap,
        shared[..., 0],
        np.take_along_axis(
            shared, np.broadcast_to((lengths - 1)[..., None], (*shape, 1)), axis=3
        ),
        edge_conf,
        prior,
        vote,
        repeats,
        edge_in,
        same,
        dispersion,
        energy,
    )
    # Only pair-level content and observable responses enter the link fit.
    basic = cat(
        lengths,
        confidence[:, :, None, :],
        p,
        local,
        p.max(2, keepdims=True),
        (p * p).sum(2, keepdims=True),
        z,
    )
    return z, basic


def fit_links(z, assignment, ridge=12.0):
    """Supervised permutation likelihood, enumerating the 24 matchings."""
    try:
        from scipy.optimize import minimize
        from scipy.special import softmax, logsumexp
    except ImportError as exc:
        raise ImportError(
            "For permutation fitting install origami-local[inquiry]"
        ) from exc

    scale = z.std((0, 1, 2), dtype=float).clip(1e-4)
    grid = np.einsum("kij,nijf->nkf", MATCH, z / scale)
    truth = np.eye(4)[assignment]
    if not np.all(truth.sum(1) == 1):
        raise ValueError("expected a permutation")
    target = np.einsum("nij,nijf->f", truth, z / scale)

    def loss(w):
        s = grid @ w
        return (
            logsumexp(s, axis=1).sum() - target @ w + ridge * (w @ w) / 2,
            np.einsum("nk,nkf->f", softmax(s, axis=1), grid) - target + ridge * w,
        )

    fit = minimize(
        loss,
        np.zeros(z.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=300),
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x / scale


def queries(z, basic, w, mode):
    """Same shared marginal, profile and number of features in every basis."""
    s = z @ w
    p = match(s)
    c = cube(z)
    if mode == "orig":
        u = contrast(c)
    elif mode == "raw":
        u = c
    elif mode == "rotate":
        q = np.linalg.qr(np.random.default_rng(32113).normal(size=(4, 4)))[0]
        u = c @ q
    elif mode == "broken":
        u = np.roll(contrast(c), 1, axis=2)
    else:
        raise ValueError(mode)
    x = np.concatenate(
        [
            basic,
            p[..., None],
            np.broadcast_to(p.max(2, keepdims=True), p.shape)[..., None],
            match(s, "local")[..., None],
            u.reshape(*p.shape, -1),
        ],
        -1,
    )
    return x.astype("f"), p


def allocate(values, budget=4):
    """At most one expansion per question. Exactly budget expansions per quartet."""
    if (
        values.ndim != 3
        or values.shape[1:] != (4, 4)
        or not np.isfinite(values).all()
        or budget not in range(5)
    ):
        raise ValueError("invalid score table or budget")
    order = np.argsort(-values.max(2), axis=1, kind="stable").argsort(axis=1)
    return np.where(order < budget, values.argmax(2), -1)


def decide(public, query, fetch):
    """Execute a blind plan. fetch(rows, slots) sees only committed requests."""
    ids = np.asarray(public).copy()
    q = np.asarray(query)
    if q.shape != ids.shape or q.dtype.kind not in "iu" or ((q < -1) | (q > 3)).any():
        raise ValueError("invalid plan")
    active = np.flatnonzero(q.ravel() >= 0)
    if len(active):
        reply = np.asarray(fetch(active, q.ravel()[active]))
        if reply.shape != active.shape:
            raise ValueError("one reply per request required")
        ids.flat[active] = reply
    return ids


def value(pred, p, mask):
    """Conditional expected change for each possible edge of a latent matching."""
    if mask == "joint":
        return p * pred[..., 1] + (1 - p) * pred[..., 0]
    if mask == "direct":
        return pred[..., 0]
    raise ValueError(mask)


def predict_export(bundle, x):
    """Read a numeric ridge or histogram ensemble. No pickle deserialization."""
    if "weight" in bundle:
        # Reproduce StandardScaler's two in-place float32 rounding operations
        # and Ridge's 2-D matrix-vector product even for close policy ties.
        u = x.reshape(-1, x.shape[-1]).astype("f", copy=True)
        u -= bundle["mean"].astype(u.dtype)
        u /= bundle["scale"].astype(u.dtype)
        return (u @ bundle["weight"] + bundle["intercept"]).reshape(x.shape[:-1])
    rows = x.reshape(-1, x.shape[-1])
    pred = np.full(len(rows), float(bundle["offset"]))
    for nodes in bundle["nodes"]:
        ids = np.zeros(len(rows), int)
        while True:
            f, threshold, left, right, leaf, v = nodes[ids].T
            if leaf.all():
                break
            children = np.where(
                rows[np.arange(len(rows)), f.astype(int)] <= threshold, left, right
            )
            ids = np.where(leaf, ids, children).astype(int)
        pred += v
    return pred.reshape(x.shape[:-1])


def policy_score(z, basic, w, basis, models, family, blend):
    x, p = queries(z, basic, w, basis)
    pred = np.stack([predict_export(r, x) for r in models], -1)
    return (1 - blend) * value(pred, p, family) + blend * 0.2 * p
