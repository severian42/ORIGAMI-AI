"""Optional multi-view score correction. Each table needs all eight inputs."""

import numpy as np


def remove_position_bias(scores):
    """Subtract only the fixed first-mention pattern from eight aligned rows.

    Use a common token order in every row. Accepted shapes are (8,) for the
    score difference of two fixed participants or (...,8,width) for scores
    with aligned columns. This requires no labels. It cannot process one prompt.
    """
    x = np.asarray(scores)
    if x.ndim == 1:
        return remove_position_bias(x[:, None])[:, 0]
    if (
        x.ndim < 2
        or x.shape[-2] != 8
        or x.dtype.kind not in "iuf"
        or not x.size
        or not np.isfinite(x).all()
    ):
        raise ValueError("Supply eight rows in layout, assignment, question order")
    s = np.array([1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0])[:, None]
    return x - s * np.mean(s * x, axis=-2, keepdims=True)
