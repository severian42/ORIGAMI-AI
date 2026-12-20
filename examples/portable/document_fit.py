"""Optional offline calibration. The deployed reader only needs NumPy."""

import numpy as np

GROUPS = {
    "lexical": ("text.",),
    "pointer": ("text.", "native."),
    "cosine": ("text.", "native.", "cos."),
    "relational": ("text.", "native.", "cos.", "rel."),
    "static": ("text.", "native.", "cos.", "rel.center.", "rel.question."),
}


def target(offsets, answers):
    # Multiple annotations share mass. For uncovered boundaries supervise the
    # closest available span by character overlap. Scoring never uses this proxy.
    y = np.zeros(len(offsets) + 1)
    if not answers:
        y[-1] = 1.0
    for a in answers:
        lo = a["answer_start"]
        hi = lo + len(a["text"])
        left, right = offsets.T
        overlap = np.maximum(0, np.minimum(right, hi) - np.maximum(left, lo))
        y[np.argmax(2 * overlap / (right - left + hi - lo))] += 1
    return y / y.sum()


def fit(samples, names, penalty=0.08):
    from scipy.optimize import minimize

    starts = np.cumsum([0] + [len(x) for x, y in samples])[:-1]
    sizes = np.array([len(x) for x, y in samples])
    y = np.concatenate([y for x, y in samples])
    matrix = np.concatenate([x for x, y in samples])
    # Scaling by within-question variability keeps positional features comparable.
    scale = np.maximum(np.std(matrix, axis=0), 0.05)
    for j, name in enumerate(names):
        if name in ("text.null", "native.unknown", "native.available", "native.peak"):
            scale[j] = 1.0
    output = {}
    for method, prefixes in GROUPS.items():
        use = np.array([n.startswith(prefixes) for n in names])
        X = np.ascontiguousarray((matrix[:, use] / scale[use]).astype(float))

        def loss(w):
            a = X @ w
            peak = np.maximum.reduceat(a, starts)
            e = np.exp(a - np.repeat(peak, sizes))
            total = np.add.reduceat(e, starts)
            g = X.T @ (e / np.repeat(total, sizes) - y) + penalty * w
            return (peak + np.log(total)).sum() - y @ a + 0.5 * penalty * (w @ w), g

        result = minimize(
            loss,
            np.zeros(X.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 600, "ftol": 1e-8},
        )
        if not result.success:
            raise RuntimeError(result.message)
        coeff = np.zeros(len(names))
        coeff[use] = result.x / scale[use]
        # Match the training null prevalence without using held outcomes.
        scores = matrix @ coeff
        null = starts + sizes - 1
        d = scores[null] - np.array([scores[a:b].max() for a, b in zip(starts, null)])
        unknown = y[null] > 0
        offset = 0.0
        if unknown.any() and not unknown.all():
            offset = -float(np.quantile(d, 1.0 - unknown.mean()))
        coeff[names.index("text.null")] += offset
        output[method] = coeff.tolist()
    return dict(features=names, weights=output)
