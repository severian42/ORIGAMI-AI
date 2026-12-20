"""Complete the two degrees of freedom that off, full, single and triple masks miss."""

import numpy as np
from .inverse_capability import complement_pairs


def complete_quadratic(profiles, anchors):
    """Four switches only. Exactly two anchors from different complementary pairs.

    Returns the six size-two responses. Exact for a degree-at-most-two response;
    higher-order interactions and sampling error can invalidate the result.
    """
    base = complement_pairs(profiles)
    if len(anchors) != 2 or any(k not in base for k in anchors) or sum(anchors) == 15:
        raise ValueError("Measure one pair from each of two distinct partitions")
    delta = {}
    for k, v in anchors.items():
        a = np.asarray(v, float)
        if a.shape != np.shape(base[k]) or not np.isfinite(a).all():
            raise ValueError("Invalid anchor")
        delta[k] = delta[15 - k] = a - base[k]
    missing = -sum(delta.values()) / 2
    return {k: base[k] + delta.get(k, missing) for k in base}
