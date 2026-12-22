"""Bound a receiver repair's effect on other members of a capability family."""

import numpy as np


def local_system(
    hidden, targets, rivals, risk, lift, families, lengths, *, placebo=False
):
    """Keep the requested gap unchanged on nearby examples needing a different token.

    Additional rows ask for zero incremental movement, never a fabricated target.
    Compare the same decision position within a named family. The far-neighbor
    control changes the ranking only. Fail back to the original row when alone.
    """
    h = np.asarray(hidden, dtype=float)
    ids = np.asarray(targets)
    owner = np.repeat(np.arange(len(lengths)), lengths)
    slot = np.arange(len(owner)) - np.repeat(np.cumsum([0, *lengths[:-1]]), lengths)
    family = np.asarray(families)[owner]
    if (
        h.ndim != 2
        or len(h) != len(owner)
        or len(ids) != len(h)
        or not len(risk)
        or len(risk) > 64
    ):
        raise ValueError("Inconsistent path system")
    unit = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    ix = list(risk)
    refs = list(risk)
    requested = list(lift)
    quota = min(6, (64 - len(risk)) // len(risk))
    for i in risk:
        eligible = (family == family[i]) & (slot == slot[i]) & (ids != ids[i])
        eligible[risk] = False
        candidates = np.flatnonzero(eligible)
        if not len(candidates):
            continue
        similarity = unit[candidates] @ unit[i]
        for j in candidates[
            np.argsort(similarity if placebo else -similarity, kind="stable")[:quota]
        ]:
            ix.append(j)
            refs.append(i)
            requested.append(0.0)
    return h[ix], ids[refs], np.asarray(rivals)[refs], np.asarray(requested)
