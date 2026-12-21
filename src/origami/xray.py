"""Compare additive and joint predictive information on a fixed group split."""

import numpy as np


def _matrix(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Supply finite, nonempty matrices, one row per observation")
    return x


def _view(x, fit):
    centered = x - x[fit].mean(0)
    scale = float(np.linalg.norm(centered[fit]) / np.sqrt(fit.sum()))
    return centered / (scale if scale > 0 else 1)


def _ridge(k, y, fit, tune, penalties):
    # Gram matrices are already scaled by mean training squared norm.
    mean = y[fit].mean()
    # Center the feature map using training statistics only. Centered
    # input views need not have centered tensor products.
    train_means = k[fit].mean(0, keepdims=True)
    k = k - k.mean(1, keepdims=True) - train_means + train_means.mean()
    train = k[fit]
    best = None
    for lam in penalties:
        dual = np.linalg.solve(train + lam * np.eye(len(train)), y[fit] - mean)
        pred = mean + k @ dual
        loss = np.square(y[tune] - pred[tune]).mean()
        if best is None or loss < best[0]:
            best = (float(loss), pred, lam)
    return best


def _project(x, z, y, rank):
    # Factor X.T diag(y) Z in thin coordinates. No d_x by d_z matrix
    # for wide representations. Only fit rows are used for the bases.
    a, s, u = np.linalg.svd(x, full_matrices=False)
    b, t, v = np.linalg.svd(z, full_matrices=False)
    moment = ((a * s).T * y) @ (b * t)
    left, _, right = np.linalg.svd(moment, full_matrices=False)
    return u.T @ left[:, :rank], v.T @ right.T[:, :rank]


def xray(x, z, y, *, split, groups, rank=4, penalties=(0.01, 0.1, 1.0, 10.0)):
    """Diagnose a scalar response using fit/tune/test rows separated by group.

    Retains main effects in all arms. Candidate choice is made on tune only.
    Test losses measure generalization on this supplied panel, not the order
    of an unknown ground-truth mechanism. Use modest panels (dense Gram solve).
    """
    x, z = _matrix(x), _matrix(z)
    y = np.asarray(y, float)
    n = len(x)
    if (
        len(z) != n
        or y.shape != (n,)
        or not np.isfinite(y).all()
        or len(groups) != n
        or len(split) != n
    ):
        raise ValueError("Need one scalar, group and split label per row")
    if (
        type(rank) is not int
        or rank < 1
        or not isinstance(penalties, (list, tuple))
        or not penalties
        or any(type(v) not in (int, float) or not 0 < v < np.inf for v in penalties)
    ):
        raise ValueError("Use positive rank and finite positive ridge penalties")
    by_group = {}
    for g, fold in zip(groups, split):
        if (
            not isinstance(g, str)
            or not g.strip()
            or fold not in ("fit", "tune", "test")
        ):
            raise ValueError("Use nonempty group names and fit/tune/test")
        if by_group.setdefault(g, fold) != fold:
            raise ValueError("Group crosses split boundaries")
    fit, tune, test = (np.asarray(split) == v for v in ("fit", "tune", "test"))
    if min(fit.sum(), tune.sum(), test.sum()) < 2 or fit.sum() > 2048 or n > 8192:
        raise ValueError("Use 2+ rows per split, up to 2048 fit and 8192 total")
    if rank > min(fit.sum(), x.shape[1], z.shape[1]):
        raise ValueError("Requested rank exceeds fit rows or view width")
    x, z = _view(x, fit), _view(z, fit)
    a, b = x @ x[fit].T, z @ z[fit].T
    base = a + b
    arms = {"additive": _ridge(base, y, fit, tune, penalties)}
    residual = y[fit] - arms["additive"][1][fit]
    px, pz = _project(x[fit], z[fit], residual, rank)
    left, right = _view(x @ px, fit), _view(z @ pz, fit)
    for name, joint in (
        ("full", a * b),
        ("projected", (left @ left[fit].T) * (right @ right[fit].T)),
    ):
        scale = np.diag(joint[fit]).mean()
        if scale > 0:
            joint /= scale
        arms[name] = _ridge(base + joint, y, fit, tune, penalties)
    chosen = min(arms, key=lambda key: arms[key][0])
    results = {}
    for name, (val, pred, lam) in arms.items():
        err = np.square(y[test] - pred[test])
        results[name] = dict(
            penalty=lam,
            tune_mse=val,
            test_mse=float(err.mean()),
            test_squared_errors=err.tolist(),
        )
    return dict(
        selected=chosen,
        arms=results,
        rank=rank,
        test_rows=np.flatnonzero(test).tolist(),
        gain=results["additive"]["test_mse"] - results[chosen]["test_mse"],
    )
