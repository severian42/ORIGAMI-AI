"""Experimental receiver for a proposed switch. NumPy only, no optimizer mutation.

Rows of each loss/hit table are frozen, then the ordered actions. Columns
are independent prompts, search first. Action IDs exclude the frozen row.
Learn on historical jobs only. The probability describes the joint event
on a finite new panel with the same evaluation design.
"""

from dataclasses import dataclass, asdict
import json
import numpy as np


def outcomes(loss, hit, base, minimum=0.01, tolerance=0.01):
    """Paired future gain, joint success and accuracy change for all actions."""
    l, h = np.asarray(loss, float), np.asarray(hit, float)
    if (
        l.ndim != 2
        or l.shape != h.shape
        or not 0 <= base < len(l)
        or l.shape[1] == 0
        or not np.isfinite(l).all()
        or not np.isin(h, [0, 1]).all()
    ):
        raise ValueError("invalid evaluation panel")
    g = (l[base] - l).mean(1)
    a = (h - h[base]).mean(1)
    return np.column_stack((g, (g >= minimum) & (a >= -tolerance), a))


def _normalize(x):
    x = x - x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


@dataclass
class Evidence:
    actions: np.ndarray
    winner: int
    ordinary: np.ndarray
    search: np.ndarray
    confirm: np.ndarray

    @property
    def nominee(self):
        return int(self.actions[self.winner])

    def features(self, mode):
        w = self.ordinary
        n = len(w)
        if mode == "constant":
            return (np.zeros((n, 1)),) * 3
        if mode == "identity":
            return (w[:, : self.search.shape[1] // 3],) * 3
        if mode not in ("ordinary", "paired"):
            raise ValueError(mode)
        k = self.search.shape[1] if mode == "paired" else self.search.shape[1] * 2 // 3
        return w, self.search[:, :k], self.confirm[:, :k]


def observe(loss, hit, base, split, exclude=(), *, shuffle_seed=None):
    """Nominate on search, then measure contrasts on both monitor views."""
    l, h = np.asarray(loss, float), np.asarray(hit, float)
    if (
        l.ndim != 2
        or l.shape != h.shape
        or not 0 <= base < len(l) - 1
        or min(split, l.shape[1] - split) < 2
        or not np.isfinite(l).all()
        or not np.isin(h, [0, 1]).all()
    ):
        raise ValueError("invalid monitor")
    ids = np.arange(len(l) - 1)
    actions = ids[~np.isin(ids, [base, *exclude])]
    if not len(actions):
        raise ValueError("no eligible action")
    d = l[base + 1] - l[actions + 1]
    a = h[actions + 1] - h[base + 1]
    winner = int(d[:, :split].mean(1).argmax())
    fields = [np.eye(len(ids))[actions], d.mean(1)[:, None], a.mean(1)[:, None]]
    views = []
    rng = None if shuffle_seed is None else np.random.default_rng(shuffle_seed)
    for i in (slice(None, split), slice(split, None)):
        u, v = d[:, i], a[:, i]
        r = l[0, i] - l[1:, i]
        n = u.shape[1]
        se = u.std(1, ddof=1) / np.sqrt(n)
        fields.append(
            np.column_stack(
                [
                    u.mean(1),
                    se,
                    u.mean(1) / (se + 1e-6),
                    v.mean(1),
                    abs(v).mean(1),
                    (u > 0).mean(1),
                    np.median(u, 1),
                    np.sort(u, axis=1)[:, n // 8 : n - n // 8].mean(1),
                    r[actions].mean(1),
                    r[actions].std(1),
                    h[actions + 1, i].mean(1),
                ]
            )
        )
        context = np.r_[r.mean(1), r.std(1)]
        if rng is not None:
            r = r[:, rng.permutation(n)]
        alignment = _normalize(u) @ _normalize(r).T
        views.append(
            np.column_stack(
                [np.broadcast_to(context, (len(actions), len(context))), alignment]
            )
        )
    return Evidence(actions, winner, np.column_stack(fields), *views)


def _standard(x):
    return x.mean(0), np.where(x.std(0) > 1e-8, x.std(0), 1.0)


def _whiten(x, shrink):
    val, vec = np.linalg.eigh(x.T @ x / len(x))
    return (vec / np.sqrt(np.maximum(val, 0) + shrink)) @ vec.T


def directions(x, z, y, rank, shrink):
    """Shared left/right target-aware directions, train-standardized arrays."""
    if rank < 1 or shrink <= 0:
        raise ValueError("rank and shrinkage must be positive")
    a, b = _whiten(x, shrink), _whiten(z, shrink)
    u, v = x @ a, z @ b
    mats = [(u * t[:, None]).T @ v / len(x) for t in y.T]

    def left(ops):
        m = np.hstack(ops)
        basis, sv, _ = np.linalg.svd(m, full_matrices=False)
        return basis[:, : min(rank, int((sv > 1e-9).sum()))]

    return a @ left(mats), b @ left([m.T for m in mats])


def _expand(w, x, z, p, q):
    parts = [w, x, z]
    if p.shape[1] and q.shape[1]:
        parts.append(((x @ p)[:, :, None] * (z @ q)[:, None, :]).reshape(len(x), -1))
    return np.column_stack(parts)


@dataclass
class Reliability:
    """Ridge main effects and optional cross-view products. Rank -1 uses all."""

    mode: str
    center: np.ndarray
    scale: np.ndarray
    p: np.ndarray
    q: np.ndarray
    coef: np.ndarray
    bias: np.ndarray
    minimum: float = 0.01
    probability: float = 0.5

    def predict(self, features):
        w, x, z = features
        a = (np.column_stack(features) - self.center) / self.scale
        u, v, t = np.split(a, [w.shape[1], w.shape[1] + x.shape[1]], axis=1)
        pred = _expand(u, v, t, self.p, self.q) @ self.coef + self.bias
        pred[:, 1] = np.clip(pred[:, 1], 0.0, 1.0)
        pred[:, 2] = np.clip(pred[:, 2], -1.0, 1.0)
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite forecast")
        return pred

    def assess(self, evidence):
        """Return proposed action, estimated effects and deployment decision."""
        gain, prob, accuracy = self.predict(evidence.features(self.mode))[
            evidence.winner
        ]
        return dict(
            action=evidence.nominee,
            gain=float(gain),
            prob=float(prob),
            accuracy=float(accuracy),
            accept=bool(gain >= self.minimum and prob >= self.probability),
        )

    def dumps(self):
        return json.dumps(asdict(self), default=lambda x: x.tolist(), allow_nan=False)

    @classmethod
    def loads(cls, text):
        return cls(
            **{
                k: np.array(v) if isinstance(v, list) else v
                for k, v in json.loads(text).items()
            }
        )


def fit_path(features, y, *, mode, rank, shrink, penalties):
    """Yield fits along positive ridge penalties. Independent folds must be jobs."""
    w, x, z = features
    data = np.column_stack(features)
    y = np.asarray(y, float)
    if (
        y.shape != (len(data), 3)
        or len(data) < 2
        or rank < -1
        or not np.isfinite(data).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid fit")
    center, scale = _standard(data)
    u, v, t = np.split(
        (data - center) / scale, [w.shape[1], w.shape[1] + x.shape[1]], axis=1
    )
    mean, std = _standard(y)
    if rank > 0:
        p, q = directions(v, t, (y - mean) / std, rank, shrink)
    else:
        p, q = [np.eye(a.shape[1])[:, : None if rank == -1 else 0] for a in (x, z)]
    design = _expand(u, v, t, p, q)
    c, s = _standard(design)
    f = (design - c) / s
    dual = f.shape[1] > len(f)
    gram = f @ f.T if dual else f.T @ f
    values, basis = np.linalg.eigh(gram)
    rhs = basis.T @ (y - mean if dual else f.T @ (y - mean))
    for penalty in penalties:
        if penalty <= 0:
            raise ValueError("positive penalty required")
        coef = basis @ (rhs / (np.maximum(values, 0) + penalty * len(f))[:, None])
        if dual:
            coef = f.T @ coef
        coef = coef / s[:, None]
        yield Reliability(mode, center, scale, p, q, coef, mean - c @ coef)
