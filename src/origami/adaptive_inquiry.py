"""Adaptive one-shot evidence routing under unreliable delivery.

All predictions have shape [quartets, questions, sources, ...]. Only the
controller that has committed a query may evaluate its private reply.
"""

import numpy as np
from .active_inquiry import queries
from .language_memory import match
from .intervention import choose


def null_posterior(scores, docs):
    """Allow aliases and unmatched queries. A missing link has row-neutral logit."""
    n = len(scores)
    if scores.shape != (n, 4, 4) or docs.shape != (n, 4, 6):
        raise ValueError("expected four six-token previews in each group")
    aliases = (docs[:, :, None] == docs[:, None, :]).all(-1)
    first = aliases.argmax(-1)
    dummy = first != np.arange(4)
    # Replace surplus copies by an unmatched option. The same slot can be
    # opened under either alias, so both get the complete source probability.
    centered = scores - scores.mean(2, keepdims=True)
    grid = match(np.where(dummy[:, None, :], 0.0, centered))
    support = np.take_along_axis(grid, first[:, None, :], axis=2)
    null = (grid * dummy[:, None, :]).sum(-1)
    return support, null, aliases.sum(-1)


def public_features(z, b, docs, w, basis):
    x, p = queries(z, b, w, basis)
    support, null, counts = null_posterior(z @ w, docs)
    ext = np.stack(
        np.broadcast_arrays(support, null[:, :, None], counts[:, None, :]), -1
    )
    return np.concatenate([x, ext], -1).astype("f"), p, support


def reply_features(
    x, old, oldconf, public_ll, proposal, newconf, status, reply_ll, returned, mode
):
    """Score each pair separately. Never form statistics across private responses."""
    n = old.shape[0]
    if proposal.shape != (n, 4, 4) or status.shape != (n, 4):
        raise ValueError("malformed reply packet")
    status = np.broadcast_to(status[:, None, :], proposal.shape)
    ok = status >= 0
    d = np.broadcast_to(returned[:, None, :, :], (*proposal.shape, returned.shape[-1]))
    # Keep unavailable slots inert, including any logged counterfactual payloads.
    target = np.where(ok, proposal, old[:, :, None])
    newer = np.where(ok[..., None], newconf, oldconf[:, :, None])
    was = np.broadcast_to(oldconf[:, :, None, :], newer.shape)
    ll = np.where(ok, reply_ll, public_ll)
    a = np.where(ok[..., None], d, -1)
    old_hit = a == old[:, :, None, None]
    new_hit = a == target[..., None]
    shared = np.stack(
        [
            ok,
            status == 1,
            old[:, :, None] == target,
            public_ll,
            ll,
            old_hit.any(-1),
            new_hit.any(-1),
            old_hit[..., 6:].any(-1),
            new_hit[..., 6:].any(-1),
            old_hit.sum(-1),
            new_hit.sum(-1),
        ],
        -1,
    )
    left = np.concatenate([was, public_ll[..., None]], -1)
    right = np.concatenate([newer, ll[..., None]], -1)
    if mode == "orig":
        u = right - left
    elif mode == "raw":
        u = right
    elif mode == "rotate":
        u = (right + left) / np.sqrt(2.0)
    elif mode == "broken":
        u = np.zeros_like(right)
    else:
        raise ValueError(mode)
    return np.concatenate([x, shared, newer, left, u], -1).astype("f")


def allocate(gain, harm, *, budget=2, penalty=1.0, force=True):
    """One query per chosen row. A constant shift fixes exact query count."""
    net = gain - penalty * harm
    shift = (1.0 + np.abs(net).max(axis=(-1, -2), keepdims=True)) if force else 0.0
    return choose(gain + shift, harm, 1.0, budget=budget, penalty=penalty)


def release(prior, selected, returned, gain, harm, *, penalty=1.0):
    """Accept only when the expected benefit exceeds the expected harm."""
    accept = choose(gain[..., None], harm[..., None], 1.0, penalty=penalty) >= 0
    return np.where((selected >= 0) & accept, returned, prior)


def selected(a, q):
    idx = np.indices(q.shape)
    return a[idx[0], idx[1], q.clip(0)]


def decide(prior, q, reply, gain, harm, penalty=1.0):
    return release(
        prior,
        q,
        selected(reply, q),
        selected(gain, q),
        selected(harm, q),
        penalty=penalty,
    )


def probabilities(model, features):
    """Numeric logistic and gradient-boosted forecasts, no pickle loading."""
    x = features.reshape(-1, features.shape[-1]).astype("f", copy=True)
    if "weight" in model:
        x -= model["mean"].astype("f")
        x /= model["scale"].astype("f")
        logits = x @ model["weight"].T + model["base"]
    else:
        logits = np.broadcast_to(model["base"].reshape(1, -1), (len(x), 3)).copy()
        for iteration in model["trees"]:
            for c, nodes in enumerate(iteration):
                j = np.zeros(len(x), int)
                while True:
                    f, cut, l, r, leaf, score = nodes[j].T
                    if leaf.all():
                        break
                    j = np.where(
                        leaf,
                        j,
                        np.where(x[np.arange(len(x)), f.astype(int)] <= cut, l, r),
                    ).astype(int)
                logits[:, c] += score
    p = np.exp(logits - logits.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True))[:, 1:].reshape(*features.shape[:-1], 2)


def ask(model, obs, config, budget=2, force=True):
    """Commit on public features only."""
    regime = config["route"]
    alpha = config["alpha"]
    p = obs["u"]
    if regime in ("direct", "anticipate"):
        v = probabilities(model, obs["x"])
        gain = (1 - alpha) * v[..., 0] + alpha * 0.25 * p
        harm = (1 - alpha) * v[..., 1]
    else:
        p = obs["p"] if regime == "closed" else obs["u"]
        gain = p * (1 - alpha * np.exp(obs["conf"][..., 0, None]))
        harm = np.zeros_like(gain)
    return allocate(gain, harm, budget=budget, force=force), gain - harm


def run_policy(model, gate, obs, config, provider, budget=2, force=True):
    """provider(rows, columns) returns IDs and **selected** reply features only."""
    q, utility = ask(model, obs, config, budget, force)
    rows = np.flatnonzero(q.ravel() >= 0)
    v = obs["old"].copy()
    gain = np.zeros_like(v, dtype=float)
    harm = gain.copy()
    if len(rows):
        y, features = provider(rows, q.ravel()[rows])
        assert y.shape == rows.shape and features.shape[0] == len(rows)
        v.flat[rows] = y
        prob = probabilities(gate, features)
        gain.flat[rows] = prob[:, 0]
        harm.flat[rows] = prob[:, 1]
    return dict(
        plan=q,
        utility=utility,
        reply=v,
        gain=gain,
        harm=harm,
        answer=release(obs["old"], q, v, gain, harm, penalty=config["penalty"]),
    )
