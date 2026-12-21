"""Paired feature transfer. No hooks, checkpoint writes or hidden fallback."""

from dataclasses import dataclass, field
import numpy as np
from .xray import _matrix
from .anchoring import _number


@dataclass(frozen=True)
class Bridge:
    method: str
    accepted: bool
    report: dict
    _source: np.ndarray = field(repr=False, compare=False)
    _native: np.ndarray = field(repr=False, compare=False)
    _left: np.ndarray = field(repr=False, compare=False)
    _right: np.ndarray = field(repr=False, compare=False)

    def transform(self, x):
        """Return None on abstention, including when the view widths differ."""
        if not self.accepted:
            return None
        x = _matrix(x)
        if x.shape[1] != len(self._source):
            raise ValueError("Source view has the wrong width")
        return self._native + ((x - self._source) @ self._left) @ self._right


def _pairing_check(x, y, groups):
    """Empirical fit-only control. Shuffle pairings within repeated groups."""
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    blocks = [np.flatnonzero(ids == i) for i, n in enumerate(counts) if n > 1]
    if not blocks:
        blocks = [np.arange(len(ids))]

    def gram(view):
        a = np.zeros_like(view)
        for idx in blocks:
            a[idx] = view[idx] - view[idx].mean(0)
        k = a @ a.T
        return k / max(1e-30, np.linalg.norm(k))

    a, b = gram(x), gram(y)
    actual = float((a * b).sum())
    rng = np.random.default_rng(42)
    ge = 0
    order = np.arange(len(groups))
    for _ in range(63):
        for idx in blocks:
            order[idx] = rng.permutation(idx)
        ge += int((a * b[np.ix_(order, order)]).sum() >= actual - 1e-12)
    return dict(alignment=actual, permutations=63, matched_or_better=ge, passed=ge < 3)


def fit_bridge(source, native, *, split, groups, receiver=None, min_gain=0.05):
    """Learn a map from matched source and native rows with a fixed linear receiver.

    Select on tune rows. Confirm once against a training-mean prediction
    and, for equal widths, against passing the source through unchanged.
    Require gain in both output MSE and group-centered output MSE.
    """
    x, y = _matrix(source), _matrix(native)
    _number(min_gain, limit=1)
    if (
        len(x) != len(y)
        or len(groups) != len(x)
        or len(split) != len(x)
        or len(x) > 8192
    ):
        raise ValueError("Use up to 8192 aligned rows, one group and split per pair")
    seen = {}
    for g, s in zip(groups, split):
        if (
            not isinstance(g, str)
            or not g.strip()
            or s not in ("fit", "tune", "confirm")
        ):
            raise ValueError("Use named groups and fit/tune/confirm")
        if seen.setdefault(g, s) != s:
            raise ValueError("Group crosses split boundaries")
    fit, tune, confirm = (np.asarray(split) == s for s in ("fit", "tune", "confirm"))
    if min(fit.sum(), tune.sum(), confirm.sum()) < 2 or fit.sum() > 2048:
        raise ValueError("Need at least two rows per split, at most 2048 for fitting")
    if receiver is not None:
        receiver = _matrix(receiver)
        if receiver.shape[0] != y.shape[1]:
            raise ValueError("Receiver must have shape [native_width, outputs]")

    def read(v):
        return v if receiver is None else v @ receiver

    mx, my = x[fit].mean(0), y[fit].mean(0)
    a, b = x[fit] - mx, y[fit] - my
    u, s, v = np.linalg.svd(a, full_matrices=False)
    ok = s > max(1e-12, 1e-9 * s[0])
    if not ok.any():
        raise ValueError("Source anchors have no variation")
    u, s, v = u[:, ok], s[ok], v[ok]
    # Thin rectangular Procrustes on the observed support. It cannot
    # identify a rotation on dimensions not spanned by the anchor pairs.
    q, t, h = np.linalg.svd((s[:, None] * u.T) @ b, full_matrices=False)
    stable = t > max(1e-12, t[0] * 1e-9)
    scale = t[stable].sum() / max(1e-30, np.sum((a @ v.T @ q[:, stable]) ** 2))
    candidates = {"procrustes": (v.T @ q[:, stable], scale * h[stable])}
    for penalty in (0.001, 0.03, 1.0):
        shrink = s / (s * s + penalty * s[0] ** 2)
        candidates[f"ridge_{penalty:g}"] = (v.T, shrink[:, None] * (u.T @ b))

    def evaluate(mask, cands):
        # Subtract a separate offset per repeated group. For singleton
        # panels compare variation about the panel mean. Never deploy these
        # evaluation-only means, or use them to fit a map.
        ids = np.asarray(groups)[mask]
        _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
        if counts.max() == 1:
            inv = np.zeros_like(inv)
            counts = np.array([len(ids)])

        def center(v):
            means = np.zeros((len(counts), v.shape[1]))
            np.add.at(means, inv, v)
            return v - (means / counts[:, None])[inv]

        target = read(y[mask])

        def error(pred):
            residual = read(pred) - target
            pair = (
                float(np.square(residual).mean()),
                float(np.square(center(residual)).mean()),
            )
            if not np.isfinite(pair).all():
                raise ValueError("Nonfinite bridge score")
            return dict(mse=pair[0], contrast_mse=pair[1])

        baseline = {"mean": error(my)}
        if x.shape[1] == y.shape[1]:
            baseline["identity"] = error(x[mask])
        scores = {
            k: error(my + ((x[mask] - mx) @ l) @ r) for k, (l, r) in cands.items()
        }
        return baseline, scores

    def ratio(ref, scores):
        # Both absolute responses and relative changes must improve.
        ratios = []
        for metric, value in scores.items():
            best = min(row[metric] for row in ref.values())
            ratios.append(value / best if best > 1e-20 else float("inf"))
        return max(ratios)

    refs, scores = evaluate(tune, candidates)
    key = min(scores, key=lambda key: ratio(refs, scores[key]))
    base, held = evaluate(confirm, {key: candidates[key]})
    worst = max(ratio(refs, scores[key]), ratio(base, held[key]))
    pairing = _pairing_check(x[fit], read(y[fit]), np.asarray(groups)[fit])
    accepted = worst < 1 and worst <= 1 - min_gain and pairing["passed"]
    report = dict(
        pairing=pairing,
        tune={**refs, **scores},
        confirm={**base, **held},
        min_gain=min_gain,
        counts=[int(m.sum()) for m in (fit, tune, confirm)],
    )
    return Bridge(key, accepted, report, mx, my, *candidates[key])
