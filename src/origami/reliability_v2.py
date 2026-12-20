"""Forecast generalization on two future blocks from paired early pilots."""

import itertools, json
from dataclasses import dataclass, asdict
import numpy as np

if __package__:
    from .reliability import directions
else:
    from reliability import directions

VERTICES = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]])


def coherent(p):
    """Euclidean closest feasible (P(A), P(B), P(A and B)), for batched triples."""
    x = np.asarray(p, float)
    if x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("finite probability triples required")
    flat = x.reshape(-1, 3)
    best = np.empty_like(flat)
    dist = np.full(len(flat), np.inf)
    for n in range(1, 5):
        for ix in itertools.combinations(range(4), n):
            v = VERTICES[list(ix)]
            diff = v[1:] - v[0]
            a = (flat - v[0]) @ np.linalg.pinv(diff)
            valid = (a >= -1.0e-12).all(1) & (a.sum(1) <= 1 + 1.0e-12)
            q = v[0] + a @ diff
            d = ((q - flat) ** 2).sum(1)
            use = valid & (d < dist)
            best[use] = q[use]
            dist[use] = d[use]
    return np.clip(best.reshape(x.shape), 0, 1)


def _corr(d):
    a = d - d.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-10)


def observations(
    logits, labels, targets, diagnostics, reference, *, mode="paired", shuffle=None
):
    """Build candidate-by-feature matrices for two paired monitor formats."""
    z = np.asarray(logits, float)
    if z.ndim != 5 or z.shape[1] != 2 or z.shape[3] != 2 or not 0 <= reference < len(z):
        raise ValueError("need [action,2 times,prompt,2 formats,class]")
    n, _, m, _, c = z.shape
    if (
        np.shape(labels) != (m,)
        or np.shape(targets)[0] != n
        or not np.isfinite(z).all()
    ):
        raise ValueError("incompatible pilot observations")
    use = np.delete(np.arange(n), reference)
    eye = np.eye(n)
    if mode == "identity":
        return (eye[use],) * 3
    if mode not in ["paired", "ordinary"]:
        raise ValueError(mode)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    mask = np.eye(c)[labels][:, None, :]
    l = np.log(np.exp(z).sum(-1)) - (z * mask).sum(-1)
    hit = (z.argmax(-1) == np.asarray(labels)[:, None]).astype(float)
    d = l[reference] - l
    v = hit - hit[reference]
    t = np.asarray(targets, float)
    features = [
        eye,
        t.max(2).mean(1)[:, None],
        (abs(t - t[0])).mean((1, 2))[:, None],
        (abs(t - t[reference])).mean((1, 2))[:, None],
    ]
    rng = None if shuffle is None else np.random.default_rng(shuffle)

    def mix(a):
        return a if rng is None else a[:, rng.permutation(m)]

    sides = []
    for j in [0, 1]:
        main = []
        for i in [0, 1]:
            g = d[:, i, :, j]
            a = v[:, i, :, j]
            loss = l[:, i, :, j]
            main.append(
                np.column_stack(
                    [
                        loss.mean(1),
                        loss.std(1),
                        g.mean(1),
                        g.std(1),
                        np.median(g, 1),
                        (g > 0).mean(1),
                        a.mean(1),
                        abs(a).mean(1),
                        hit[:, i, :, j].mean(1),
                        p[:, i, :, j].max(2).mean(1),
                    ]
                )
            )
        main.append((l[:, 0, :, j] - l[:, 1, :, j]).mean(1)[:, None])
        if mode == "paired":
            u = _corr(d[:, 1, :, j])
            main.extend([u @ mix(u).T, u @ mix(_corr(d[:, 1, :, 1 - j])).T])
        sides.append(np.column_stack(main))
    if mode == "paired":
        u = d[:, 1, :, 0]
        v2 = mix(d[:, 1, :, 1])
        features.extend(
            [
                np.column_stack(
                    [
                        (u * v2).mean(1),
                        (np.sign(u) == np.sign(v2)).mean(1),
                        np.minimum(u, v2).mean(1),
                    ]
                ),
                np.broadcast_to(diagnostics, (n, len(diagnostics))),
            ]
        )
    return tuple(a[use] for a in [np.column_stack(features), *sides])


def persistence(loss, reference, minimum=0.02):
    """Paired gains, marginal indicators and intersection. Excludes reference."""
    a = np.asarray(loss, float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not np.isfinite(a).all()
        or not 0 <= reference < len(a)
    ):
        raise ValueError("expected two finite losses per action")
    g = np.delete(a[reference] - a, reference, axis=0)
    b = g >= minimum
    return np.column_stack([g, b, b.all(1)])


def _design(z, width, p, q):
    w, x, y = np.split(z, np.cumsum(width)[:2], axis=1)
    return np.column_stack(
        [z, ((x @ p)[:, :, None] * (y @ q)[:, None, :]).reshape(len(w), -1)]
    )


@dataclass
class ReliabilityV2:
    center: np.ndarray
    scale: np.ndarray
    width: list
    p: np.ndarray
    q: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    mode: str

    def predict(self, features, project=True):
        if [a.shape[1] for a in features] != self.width:
            raise ValueError("unexpected feature layout")
        z = (np.column_stack(features) - self.center) / self.scale
        ans = _design(z, self.width, self.p, self.q) @ self.coef + self.intercept
        ans[:, 2:] = coherent(ans[:, 2:]) if project else np.clip(ans[:, 2:], 0, 1)
        return ans

    def dumps(self):
        return json.dumps(asdict(self), default=lambda v: v.tolist(), allow_nan=False)

    @classmethod
    def loads(cls, s):
        return cls(
            **{
                k: v if k in ["mode", "width"] else np.array(v)
                for k, v in json.loads(s).items()
            }
        )


def fit_path(features, y, mode, rank, shrink, penalties):
    x = np.column_stack(features)
    y = np.asarray(y, float)
    if (
        y.shape != (len(x), 5)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or rank < -1
    ):
        raise ValueError("invalid training table")
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1.0e-6)
    width = [a.shape[1] for a in features]
    z = (x - mu) / sd
    _, u, v = np.split(z, np.cumsum(width)[:2], axis=1)
    target = y - y.mean(0)
    if rank > 0:
        p, q = directions(u, v, target / np.maximum(y.std(0), 1.0e-6), rank, shrink)
    else:
        p, q = [np.eye(a.shape[1])[:, : None if rank == -1 else 0] for a in (u, v)]
    a = _design(z, width, p, q)
    center = a.mean(0)
    scale = np.maximum(a.std(0), 1.0e-6)
    f = (a - center) / scale
    gram = f @ f.T
    e, b = np.linalg.eigh(gram)
    rhs = b.T @ target
    for lam in penalties:
        if lam <= 0:
            raise ValueError("positive ridge required")
        coef = (
            f.T
            @ b
            @ (rhs / (np.maximum(e, 0) + lam * len(f))[:, None])
            / scale[:, None]
        )
        yield ReliabilityV2(mu, sd, width, p, q, coef, y.mean(0) - center @ coef, mode)
