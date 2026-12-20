"""Anytime likelihood sets and robust action selection for a finite hypothesis catalog."""

import numpy as np


def plausible(log_likelihood, alpha=0.05):
    """Keep each state whose likelihood exceeds alpha times the uniform mixture.

    Requires genuine common-data likelihoods. Under each in-catalog state the
    chance of ever excluding it is at most alpha, also at adaptive times.
    """
    v = np.asarray(log_likelihood, float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or not (0 < alpha < 1):
        raise ValueError("Expected finite log likelihoods and alpha in (0,1)")
    v = v - v.max()
    return v > np.log(alpha * np.exp(v).mean())


def commit(live, acceptable, costs):
    """Cheapest common acceptable action. None means more evidence is needed.

    Include an explicit action for proved infeasibility if that is an answer.
    """
    live = np.asarray(live)
    good = np.asarray(acceptable)
    price = np.asarray(costs, float)
    if (
        live.dtype != bool
        or good.dtype != bool
        or live.ndim != 1
        or not live.any()
        or price.ndim != 1
        or not price.size
        or good.shape != (live.size, price.size)
        or not np.isfinite(price).all()
        or (price < 0).any()
    ):
        raise ValueError("Invalid state, action or cost table")
    keep = np.flatnonzero(good[live].all(0))
    return int(keep[price[keep].argmin()]) if keep.size else None
