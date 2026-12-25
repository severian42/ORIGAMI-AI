"""Learn scalar response curves from the same short probes used for predictive charts."""

import numpy as np


def _compress(x, y, eps):
    # Subdivide where a chord most disagrees with the measured transfer.
    if eps == 0:
        return [x.tolist(), y.tolist()]
    keep = {0, len(x) - 1}
    todo = [(0, len(x) - 1)]
    size = max(float(np.ptp(y)), 1e-8)
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        error = abs(np.interp(x[a : b + 1], x[[a, b]], y[[a, b]]) - y[a : b + 1])
        i = a + int(error.argmax())
        if a < i < b and error[i - a] > eps * size:
            keep.add(i)
            todo.extend([(a, i), (i, b)])
    cols = sorted(keep)
    return [x[cols].tolist(), y[cols].tolist()]


def curves(k, cache, baseline=False):
    obs = {s: float(np.mean(values)) for s, values in cache.items()}
    data = []
    for j in range(k):
        pairs = [
            (obs[s[:-1]], v)
            for s, v in obs.items()
            if s and s[-1] == j and s[:-1] in obs
        ]
        if len(pairs) < 8:
            return []
        source, target = np.array(pairs).T
        x, ix = np.unique(source, return_inverse=True)
        if len(x) < 4:
            return []
        y = np.bincount(ix.reshape(-1), weights=target) / np.bincount(ix.reshape(-1))
        data.append((x, y))
    return [
        dict(
            family="curve",
            dimension=1,
            initial=obs[()],
            knots=[_compress(x, y, eps) for x, y in data],
            penalty=eps,
        )
        for eps in ((0.0,) if baseline else (0.0, 0.002, 0.01, 0.04))
    ]
