"""Two-round evidence acquisition with a paid reply interface.

Public arrays are [boards, four questions, four endpoints, ...]. All private
operations consume only the packet delivered on the currently selected edge.
"""

import numpy as np
from .adaptive_inquiry import probabilities
from .language_memory import match
from .active_inquiry import predict_export


def identity(docs, packet, slots):
    """Infer where a returned source was advertised without seeing an endpoint map."""
    ok = packet["valid"]
    same = np.all(docs == packet["docs"][:, None, :6], axis=2)
    g = np.arange(len(slots))
    wrong = ok & ~same[g, slots]
    # Only invert an unambiguous two-way exchange.
    swap = wrong & (same.sum(1) == 1)
    dest = np.where(swap, same.argmax(1), slots)
    return dest, swap


def link_features(obs, row, slot, pkt):
    g = np.arange(len(row))
    j, swap = identity(obs["docs"], pkt, slot)
    d = pkt["docs"]
    head = obs["heads"][g, row]
    hits = ((head[:, :, None] == d[:, None]) & (head[:, :, None] >= 0)).any(2)
    prefix_ll = obs["ll"][g, row, j]
    length = (head >= 0).sum(1)
    scores = pkt["conf"]
    return np.column_stack(
        [
            pkt["ll"] - prefix_ll,
            (pkt["ll"] - prefix_ll) / length,
            hits.sum(1),
            hits[g, length - 1],
            scores[:, 0] - obs["conf"][g, row, 0],
            (pkt["word"] == obs["old"][g, row]),
            (d == pkt["word"][:, None]).any(1),
            (d == obs["old"][g, row, None]).any(1),
        ]
    )


def observe(obs, row, slot, pkt, gate, mode):
    g = np.arange(len(row))
    ok = pkt["valid"]
    dest, swap = identity(obs["docs"], pkt, slot)
    was = obs["old"][g, row]
    target = np.where(ok, pkt["word"], was)
    new = np.where(ok[:, None], pkt["conf"], obs["conf"][g, row])
    ll0 = obs["ll"][g, row, slot]
    ll = np.where(ok, pkt["ll"], ll0)
    oldhit = pkt["docs"] == was[:, None]
    newhit = pkt["docs"] == target[:, None]
    shared = np.column_stack(
        [
            ok,
            ok & ~swap,
            was == target,
            ll0,
            ll,
            oldhit.any(1),
            newhit.any(1),
            oldhit[:, 6:].any(1),
            newhit[:, 6:].any(1),
            oldhit.sum(1),
            newhit.sum(1),
        ]
    )
    left = np.column_stack([obs["conf"][g, row], ll0])
    right = np.column_stack([new, ll])
    x = np.column_stack(
        [
            obs["x"][g, row, slot],
            shared,
            new,
            left,
            right - left if mode == "orig" else right,
        ]
    ).astype("f")
    ph = probabilities(gate, x)
    return dict(
        pointer=target,
        gain=ph[:, 0],
        harm=ph[:, 1],
        dest=dest,
        swap=swap,
        valid=ok,
        features=link_features(obs, row, slot, pkt),
    )


def candidate_matrix(obs, row, slot, pkt, lex):
    """Candidate set includes the incumbent, neural reply and eligible paid words."""
    g = np.arange(len(row))
    j, swap = identity(obs["docs"], pkt, slot)
    d = pkt["docs"]
    old = obs["old"][g, row]
    ptr = pkt["word"]
    head = obs["heads"][g, row]
    length = (head >= 0).sum(1)
    cand = np.column_stack([old, ptr, d])
    safe = np.maximum(cand, 0)
    whitelist = lex["group"][safe]
    ban = (whitelist[:, :, None] == lex["group"][head.clip(0)][:, None, :]).any(2)
    valid = (cand > 0) & (whitelist > 0) & ~ban
    valid[:, 0] = True
    valid[:, 1] = pkt["valid"]
    valid[:, 1:] &= pkt["valid"][:, None]
    same = cand[:, :, None] == d[:, None, :]
    pos = np.where(same.any(2), same.argmax(2), 33)
    t = np.arange(d.shape[1])
    hits = ((d[:, :, None] == head[:, None, :]) & (head[:, None, :] >= 0)).any(2)
    near = np.min(np.where(hits[:, None, :], abs(pos[:, :, None] - t), 40), 2)
    prev = d[g[:, None], (pos - 1).clip(0, 31)]
    last = head[g, length - 1]
    oldconf = obs["conf"][g, row]
    prob = obs["u"][g, row, j]
    shared = np.column_stack(
        [
            oldconf,
            pkt["conf"],
            pkt["ll"] - obs["ll"][g, row, j],
            pkt["ll"] / length,
            prob,
            obs["u"][g, row, slot],
            swap,
            ptr == old,
            length,
            hits.sum(1),
        ]
    )
    z = np.stack(
        [
            cand == old[:, None],
            cand == ptr[:, None],
            pos,
            pos < 6,
            same.sum(2),
            (prev == last[:, None]) & (pos > 0) & (pos < 32),
            near,
            lex["length"][safe],
            lex["capital"][safe],
            np.log1p(safe),
        ],
        axis=-1,
    )
    x = np.concatenate(
        [z, np.broadcast_to(shared[:, None], (*z.shape[:2], shared.shape[1]))], axis=2
    )
    return cand, valid, x.astype("f")


def rerank(obs, row, slot, pkt, lex, trees):
    cand, valid, x = candidate_matrix(obs, row, slot, pkt, lex)
    # Equal features for repeated IDs. Prefer the incumbent on an exact tie.
    # Score all fixed-width positions, including inert padding, for equal work.
    logit = predict_export(trees, x)
    p = 1 / (1 + np.exp(-logit.clip(-80, 80)))
    g = np.arange(len(cand))
    p[~valid] = 0
    orig = p[:, 0].copy()
    p[cand == cand[:, :1]] = 0
    best = 1 + p[:, 1:].argmax(1)
    return cand[g, best], p[g, best], orig


def revise(obs, row, slot, first, link, weight=1.0, invert=True, broken=False):
    """Update one link's odds and marginalize over the 24 possible assignments."""
    g = np.arange(len(row))
    dest = first["dest"]
    swap = first["swap"] & invert
    mapping = np.broadcast_to(np.arange(4), (len(g), 4)).copy()
    mapping[g, slot] = np.where(swap, dest, slot)
    mapping[g, dest] = np.where(swap, slot, dest)
    s = obs["score"].copy()
    v = first["features"]
    evidence = ((v - link["mean"]) / link["scale"]) @ link["weight"] + link["offset"]
    col = (dest + 1) % 4 if broken else dest
    s[g, row, col] += weight * np.clip(evidence, -5.0, 5.0) * first["valid"]
    delta = match(s) - obs["p"]
    return mapping, delta


def decision(obs, row, first, config):
    """Propose a replacement and estimate its net advantage over the prior."""
    g = np.arange(len(row))
    old = obs["old"][g, row]
    penalty = config["penalty"]
    pointer = first["pointer"]
    answer = pointer.copy()
    score = first["gain"] - penalty * first["harm"]
    if config["verify"] == "force":
        score = np.ones(len(row))
    if config["verify"] == "rank":
        answer = first["alt"]
        score = first["alt_prob"] - penalty * first["old_prob"]
    if config["verify"] == "hybrid":
        novel = (first["alt"] != pointer) & (
            first["alt_prob"] > np.maximum(0.15, first["old_prob"] * penalty)
        )
        answer = np.where(novel, first["alt"], pointer)
        score = np.where(novel, first["alt_prob"] - penalty * first["old_prob"], score)
    accepted = first["valid"] & (score > 0) & (answer != old) & (answer > 0)
    return np.where(accepted, answer, old), np.where(accepted, score, 0.0)


def packet_scores(obs, row, slot, pkt, models, mode):
    post = observe(obs, row, slot, pkt, models["gate"], mode)
    alt, new, old = rerank(obs, row, slot, pkt, models["lex"], models["trees"])
    post.update(alt=alt, alt_prob=new, old_prob=old)
    return post


def first_request(obs, cfg):
    """First commitment is independent of any private response."""
    u = obs["route"]
    gain = u[..., 0] - u[..., 1]
    if "random" in obs:
        gain = obs["random"]
    elif cfg["blend"]:
        gain = (1 - cfg["blend"]) * gain + cfg["blend"] * 0.25 * obs["u"]
    i, j = divmod(gain.reshape(-1, 16).argmax(1), 4)
    return i, j, gain


def second_request(obs, cfg, first, row, slot, score, margin, link):
    """Remap a proven swap, update document associations and price a retry."""
    g = np.arange(len(row))
    plan = cfg["plan"]
    mapping, delta = revise(
        obs,
        row,
        slot,
        first,
        link,
        cfg["weight"],
        invert=plan in ("map", "joint"),
        broken=cfg.get("wrong", False),
    )
    if plan == "static":
        mapping = np.tile(np.arange(4), (len(g), 1))
    value = score.copy()
    if plan == "joint":
        value += 0.25 * delta
    value = np.take_along_axis(value, mapping[:, None, :], axis=2)
    if plan != "static":
        value[g[~first["valid"]], :, slot[~first["valid"]]] = -np.inf
    if plan == "static" or cfg["retry"] == 0:
        value[g, row, :] = -np.inf
    else:
        # A duplicate answer cannot supply another independent improvement.
        value[g, row, :] -= margin[:, None] + cfg["retry"]
    value[g, row, slot] = -np.inf
    k, l = divmod(value.reshape(-1, 16).argmax(1), 4)
    assert np.isfinite(value[g, k, l]).all()
    return k, l, value[g, k, l]


def solve(obs, models, config, fetch=None, *, scored=None):
    """Sequential receiver. The service sees one row/slot per board per call.

    The optional scored callback is for development-only cached grid searches.
    Deployment passes only fetch. Neither callback is passed a future action.
    """
    if (fetch is None) == (scored is None):
        raise ValueError("supply exactly one evidence provider")
    if config["plan"] not in ("static", "retry", "map", "joint") or config[
        "verify"
    ] not in ("gate", "rank", "hybrid", "force"):
        raise ValueError("unknown policy")

    def receive(i, j):
        if scored is not None:
            return scored(i, j)
        pkt = fetch(i.copy(), j.copy())
        return packet_scores(obs, i, j, pkt, models, config["mode"])

    i, j, score = first_request(obs, config)
    g = np.arange(len(i))
    first = receive(i, j)
    a, m = decision(obs, i, first, config)
    k, l, v = second_request(obs, config, first, i, j, score, m, models["link"])
    second = receive(k, l)
    b, n = decision(obs, k, second, config)
    out = obs["old"].copy()
    out[g, i] = a
    switch = (k != i) | (n > m)
    out[g[switch], k[switch]] = b[switch]
    return dict(
        answer=out,
        rows=np.stack([i, k], 1),
        slots=np.stack([j, l], 1),
        pointers=np.stack([first["pointer"], second["pointer"]], 1),
        proposed=np.stack([a, b], 1),
        values=np.stack([score[g, i, j], v], 1),
        margins=np.stack([m, n], 1),
        valid=np.stack([first["valid"], second["valid"]], 1),
        swap=np.stack([first["swap"], second["swap"]], 1),
    )
