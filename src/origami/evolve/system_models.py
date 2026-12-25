"""Executable candidates induced from resettable terminal measurements."""

from __future__ import annotations
from itertools import product, combinations
import numpy as np
from .dynamics import _learn, _program, _run


class _Stop(Exception):
    """Local measurement allowance exhausted."""


def _words(k, low, high):
    return [s for n in range(low, high + 1) for s in product(range(k), repeat=n)]


def _features(h, degree):
    if degree == 1:
        return np.column_stack((np.ones(len(h)), h))
    i, j = np.triu_indices(h.shape[1])
    return np.column_stack((np.ones(len(h)), h, h[:, i] * h[:, j]))


def _execute(model, seq, trace=False):
    family = model["family"]
    if family == "curve":
        z = model["initial"]
        states = [z] if trace else None
        for a in seq:
            z = float(np.interp(z, *model["knots"][a]))
            if trace:
                states.append(z)
        return z, states
    if family == "grid":
        item = _run(model["program"], [str(a) for a in seq], trace)
        return float(item["answer"]), item["states"]
    if family == "finite":
        z = 0
        states = [0] if trace else None
        for a in seq:
            z = model["next"][z][a]
            if trace:
                states.append(z)
        return float(model["output"][z]), states
    h = np.array(model["initial"], float)
    states = [h.tolist()] if trace else None
    with np.errstate(over="ignore", invalid="ignore"):
        for a in seq:
            f = [1.0, *h]
            if model["degree"] == 2:
                f.extend(x * y for i, x in enumerate(h) for y in h[i:])
            h = np.asarray(f) @ np.asarray(model["maps"][a])
            if not np.isfinite(h).all() or np.max(np.abs(h)) > 1e7:
                return None, states
            if trace:
                states.append(h.tolist())
        y = float(np.dot([1.0, *h], model["read"]))
    return (y if np.isfinite(y) and abs(y) < 1e10 else None), states


def _predictions(model, seqs):
    if model["family"] in ("finite", "grid"):
        return np.array([_execute(model, s)[0] for s in seqs])
    if not seqs:
        return np.zeros(0)
    x = np.tile(model["initial"], (len(seqs), 1))
    width = max(map(len, seqs))
    symbols = np.full((len(seqs), width), -1, int)
    for i, w in enumerate(seqs):
        symbols[i, : len(w)] = w
    if model["family"] == "curve":
        value = np.full(len(seqs), model["initial"], float)
        for col in symbols.T:
            for i, knots in enumerate(model["knots"]):
                idx = col == i
                value[idx] = np.interp(value[idx], *knots)
        return value
    mats = np.array(model["maps"])
    with np.errstate(over="ignore", invalid="ignore"):
        for a in symbols.T:
            changed = a >= 0
            x[changed] = np.einsum(
                "bi,bij->bj", _features(x[changed], model["degree"]), mats[a[changed]]
            )
            x[np.max(abs(x), axis=1) > 1e7] = np.nan
        z = np.column_stack((np.ones(len(x)), x)) @ model["read"]
    return np.where(np.isfinite(z) & (abs(z) < 1e10), z, np.nan)


def _table(k, suffixes, ask, cap):
    # Rows with the same responses to all currently known experiments are one state.
    reps = [()]
    sig = lambda p: tuple(ask(p + t) for t in suffixes)
    rows = [sig(())]
    ix = {rows[0]: 0}
    edges = []
    for p in reps:
        edge = []
        for a in range(k):
            q = p + (a,)
            row = sig(q)
            if row not in ix:
                if len(reps) >= cap:
                    raise _Stop("state limit")
                ix[row] = len(reps)
                reps.append(q)
                rows.append(row)
            edge.append(ix[row])
        edges.append(edge)
    return dict(
        family="finite",
        dimension=len(reps),
        access=[list(p) for p in reps],
        experiments=[list(e) for e in suffixes],
        profiles=[list(t) for t in rows],
        output=[s[0] for s in rows],
        next=edges,
        merging=[len(set(edge[a] for edge in edges)) < len(reps) for a in range(k)],
    )


def _separate(model, w, ask, cost, priced):
    # Substitute a learned access sequence for increasingly much of the history.
    # The first endpoint is observed, the last is predicted. They must disagree.
    _, states = _execute(model, w, True)
    access = [tuple(model["access"][j]) + w[i:] for i, j in enumerate(states)]
    lo, hi = 0, len(w)
    base = ask(w)
    if base == ask(access[-1]):
        raise ArithmeticError("Invalid witness")
    while hi - lo > 1:
        if priced:
            mid = min(
                range(lo + 1, hi),
                key=lambda j: (
                    cost(access[j]) * max(j - lo, hi - j),
                    abs(2 * j - lo - hi),
                    j,
                ),
            )
        else:
            mid = (hi + lo) // 2
        if ask(access[mid]) == base:
            lo = mid
        else:
            hi = mid
    return w[hi:]


def _finite(k, ask, cost, rng, cap=20, priced=True, screen=None, enhanced=True):
    suffixes = [()]
    history = []
    answers = {}

    def get(w):
        if w not in answers:
            answers[w] = int(ask(w))
        return answers[w]

    model = None
    failure = None
    try:
        for _ in range(cap):
            candidate = _table(k, suffixes, get, cap)
            model = candidate
            witnesses = [w for w, y in answers.items() if _execute(model, w)[0] != y]
            if not witnesses:
                # Independent random words plus paths traversing two adjacent edges.
                tests = [
                    tuple(rng.integers(k, size=int(rng.integers(4, 14))).tolist())
                    for _ in range(40)
                ]
                for _ in range(32):
                    a = tuple(model["access"][int(rng.integers(model["dimension"]))])
                    t = suffixes[int(rng.integers(len(suffixes)))]
                    tests.append(a + tuple(rng.integers(k, size=2).tolist()) + t)
                if enhanced:
                    # Visit low-probability branches and repeated cycles that
                    # uniform words can miss. Complete the state cover if affordable.
                    cycles = [
                        (a,) * n + t
                        for a in range(k)
                        for n in range(2, 8)
                        for t in [(), *((i,) for i in range(k))]
                    ]
                    paths = [
                        tuple(p) + ext + t
                        for p in model["access"]
                        for ext in product(range(k), repeat=2)
                        for t in suffixes
                    ]
                    if priced:
                        paths.sort(key=cost)
                    tests = cycles + tests + paths
                    tests = list(dict.fromkeys(tests))
                elif priced:
                    tests.sort(key=cost)
                for w in tests:
                    expected = _execute(model, w)[0]
                    if w not in answers and screen is not None and screen(w, expected):
                        continue
                    if get(w) != expected:
                        witnesses = [w]
                        break
            if not witnesses:
                break
            w = min(witnesses, key=cost) if priced else witnesses[0]
            t = _separate(model, w, get, cost, priced)
            if t in suffixes:
                raise ArithmeticError("Repeated separator")
            history.append(
                dict(steps=list(w), distinction=list(t), states=model["dimension"])
            )
            suffixes.append(t)
    except _Stop as ex:
        failure = str(ex)
    if model is not None and any(
        _execute(model, w)[0] != y for w, y in answers.items()
    ):
        failure = "unfinished distinction"
        model = None
    return model, dict(refinements=history, reason=failure, distinct=len(answers))


def _grid(k, ask, seed):
    if k > 3:
        return None, {"reason": "alphabet"}
    try:
        code, info = _learn(k, {}, ask=lambda w: int(ask(w)), budget=32, seed=seed)
    except _Stop:
        return None, {"reason": "budget"}
    if code is None:
        return None, {"reason": "ambiguous" if info["survivors"] else "inconsistent"}
    return dict(
        family="grid", dimension=2, program=_program(tuple(map(str, range(k))), code)
    ), dict(survivors=info["survivors"])


def _linear_fit(z, y, lam):
    if not lam:
        return np.linalg.lstsq(z, y, rcond=1e-9)[0]
    p = np.eye(z.shape[1])
    p[0, 0] = 0
    return np.linalg.solve(z.T @ z + lam * len(z) * p, z.T @ y)


def _equations(k, ask, cost, rng, *, linear_only=False, priced=True, compressed=False):
    # A state's coordinates are answers after different continuations. Fit the
    # full shift in that chart, including intercept and possible interactions.
    suffix = _words(k, 0, 1)
    possible = _words(k, 0, 3)
    if len(possible) > 65:
        possible = possible[:65]
    possible.extend(
        tuple(rng.integers(k, size=int(rng.integers(4, 10))).tolist())
        for _ in range(100)
    )
    possible = list(dict.fromkeys(possible))
    if priced:
        possible.sort(
            key=lambda p: (
                len(p) > 0,
                sum(cost(p + (i,) + s) for i in range(k) for s in suffix),
            )
        )
    blocks = []
    for p in possible:
        try:
            rows = [
                [ask(p + a + s) for s in suffix]
                for a in [()] + [(i,) for i in range(k)]
            ]
        except _Stop:
            break
        blocks.append(rows)
        if len(blocks) >= 80:
            break
    models = []
    if len(blocks) < 6:
        return models, dict(blocks=len(blocks))
    h = np.array(blocks, dtype=float)
    x = h[:, 0, :]
    y = x[:, 0]
    mu = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-9] = 1
    h = (h - mu) / scale
    _, s, v = np.linalg.svd(h[:, 0], full_matrices=False)
    rank = min(int(np.sum(s > max(1e-8, 1e-7 * s[0]))), 6)
    views = []
    for r in range(1, rank + 1):
        views.append(("svd", v[:r].T))
    if not linear_only and not compressed:
        # Preserve actual predictive axes as well as rotated compressions.
        for r in range(1, min(rank, 3) + 1):
            for cols in combinations(range(1, k + 1), r - 1):
                views.append(("probe", np.eye(k + 1)[:, [0, *cols]]))
    for name, W in views:
        z = h @ W
        r = W.shape[1]
        if np.linalg.matrix_rank(z[:, 0], tol=1e-8) < r:
            continue
        for degree in (1,) if linear_only else (1, 2):
            feat = _features(z[:, 0], degree)
            if len(feat) < feat.shape[1] + 2:
                continue
            target = z[:, 1:].reshape(len(z), k * r)
            for lam in (0.0, 0.0001, 0.01):
                maps = (
                    _linear_fit(feat, target, lam)
                    .reshape(feat.shape[1], k, r)
                    .transpose(1, 0, 2)
                )
                read = _linear_fit(_features(z[:, 0], 1), y, lam)
                if max(abs(maps).max(), abs(read).max()) > 1e6:
                    continue
                models.append(
                    dict(
                        family="affine" if degree == 1 else "quadratic",
                        dimension=r,
                        view=name,
                        degree=degree,
                        penalty=lam,
                        initial=z[0, 0].tolist(),
                        maps=maps.tolist(),
                        read=read.tolist(),
                        basis=W.tolist(),
                        center=mu.tolist(),
                        scale=scale.tolist(),
                    )
                )
    return models, dict(blocks=len(blocks), singular=s.tolist(), rank=rank)
