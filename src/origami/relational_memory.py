"""Relational memory for six four-symbol roles with uncertain semantic keys.

Learn a signed contrast from noisy route decisions, then update context using
a sparse inverse edit. No hard-coded relevant role, order, or orientation.
"""

from itertools import product
import numpy as np

BASIS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], float)
BANK = np.array(
    [r for r in product(range(4), repeat=6) if 1 <= np.count_nonzero(r) <= 4], int
)
INDEX = {tuple(a): i for i, a in enumerate(BANK)}


def _edits(a):
    out = []
    for i in np.flatnonzero(a):
        for j in np.flatnonzero(a == 0):
            for k in (1, 2, 3):
                b = a.copy()
                b[i] = 0
                b[j] = k
                out.append(INDEX[tuple(b)])
    return np.array(out)


NEIGHBORS = tuple(_edits(a) for a in BANK)
EDGES = np.concatenate(NEIGHBORS)
DEGREE = np.array([len(a) for a in NEIGHBORS])
FLAT = BANK @ np.array([1024, 256, 64, 16, 4, 1])


def _prob(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _features(a, center):
    x = np.asarray(a, float) - center
    x = x / np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1.0e-8)
    return x.reshape(len(x), -1) / np.sqrt(x.shape[1])


class SymbolIndex:
    """A job-local semantic readout. No reference to query statistics."""

    def __init__(self, keys, indices, codes, *, reg=0.3, scale=12.0, refine=0):
        x = np.asarray(keys, float)
        i = np.asarray(indices)
        c = np.asarray(codes)
        if (
            x.ndim != 3
            or i.ndim != 1
            or i.shape != c.shape
            or i.dtype.kind not in "iu"
            or c.dtype.kind not in "iu"
            or len(np.unique(i)) != len(i)
            or np.any(i < 0)
            or np.any(i >= len(x))
            or set(c.tolist()) != set(range(4))
            or not np.isfinite(x).all()
            or reg <= 0
            or scale <= 0
            or refine < 0
        ):
            raise ValueError(
                "need finite keys and distinct exemplars covering codes 0-3"
            )
        self.center = x.mean(0)
        z = _features(x, self.center)
        support = z[i]
        y = np.eye(4)[c]
        self.weight = (
            support.T
            @ np.linalg.solve(support @ support.T + reg * np.eye(len(i)), y - 0.25)
            * scale
        )
        for _ in range(refine):
            p = _prob(z @ self.weight)
            p[i] = y
            w = p**2
            w[i] *= 3
            a = (w.T @ z) / np.maximum(w.sum(0)[:, None], 1.0e-8)
            a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.0e-8)
            self.weight = scale * a.T
        self.offset = np.zeros_like(self.center)

    def align(self, old, new):
        a, b = np.asarray(old, float), np.asarray(new, float)
        if (
            a.shape != b.shape
            or a.shape[1:] != self.center.shape
            or not len(a)
            or not np.isfinite(a - b).all()
        ):
            raise ValueError("expected repeated finite keys")
        self.offset = (b - a).mean(0)
        return self

    def read(self, keys):
        x = np.asarray(keys, float)
        if x.shape[1:] != self.center.shape or not np.isfinite(x).all():
            raise ValueError("incompatible keys")
        return _prob(_features(x, self.center + self.offset) @ self.weight)


def _code(x):
    x = np.asarray(x, float)
    if (
        x.ndim != 3
        or x.shape[1:] != (6, 4)
        or not len(x)
        or not np.allclose(x.sum(-1), 1.0, atol=1.0e-6)
        or np.any(x < 0)
    ):
        raise ValueError("expected [cases,6,4] normalized probabilities")
    return x @ BASIS.T


def moments(x, ids):
    f = _code(x)
    r = BANK[ids]
    out = np.ones((len(x), len(r)))
    for j in range(6):
        out *= f[:, j, :][:, r[:, j]]
    return out


def likelihood(x, y, ids, noise):
    y = np.asarray(y)
    if y.shape != (len(x),) or not np.isin(y, [-1, 1]).all() or not 0 < noise < 0.5:
        raise ValueError("expected +/-1 labels and noise in (0,.5)")
    z = moments(x, ids) * y[:, None] * (1 - 2 * noise)
    return np.column_stack([np.log1p(z).sum(0), np.log1p(-z).sum(0)])


def _posterior(ll, prior):
    logp = np.full_like(prior, -np.inf, dtype=float)
    np.log(prior, where=prior > 0, out=logp)
    v = ll + logp[:, None]
    v = np.exp(v - v.max())
    return v / v.sum()


def _contract(x, ids, weights):
    if len(ids) <= 24:
        return moments(x, ids) @ weights
    f = _code(x)

    def half(a):
        return (
            a[:, 0, :, None, None] * a[:, 1, None, :, None] * a[:, 2, None, None, :]
        ).reshape(len(a), 64)

    t = np.zeros(4096)
    t[FLAT[ids]] = weights
    return ((half(f[:, :3]) @ t.reshape(64, 64)) * half(f[:, 3:])).sum(1)


class RelationalMemory:
    """Rule posterior over orders 1..4. Repeated adapt calls refer to the stored source.

    An edit replaces one previously active contrast by one new role and lets the
    answer sign change. A nonzero reset probability allows unrelated rules.
    """

    def __init__(self, *, noise=0.10, beam=8, reset=0.0, stay=0.0, literal=False):
        if (
            not 0 < noise < 0.5
            or not isinstance(beam, int)
            or beam < 1
            or min(reset, stay) < 0
            or reset + stay > 1
        ):
            raise ValueError("invalid settings")
        self.noise = noise
        self.beam = beam
        self.reset = reset
        self.stay = stay
        self.literal = literal

    def fit(self, x, y):
        self.ids = np.arange(len(BANK))
        self.post = _posterior(
            likelihood(x, y, self.ids, self.noise), np.ones(len(BANK))
        )
        self.source = self.post.sum(1)
        return self

    def adapt(self, x, y):
        if not hasattr(self, "source"):
            raise ValueError("fit source before adapting")
        a = self.source
        if self.literal:
            # Conventional full Bayesian marginalization over the transition graph.
            step = np.bincount(
                EDGES, weights=np.repeat(a / DEGREE, DEGREE), minlength=len(BANK)
            )
            saved = 1.0
        else:
            ix = np.argsort(-a, kind="stable")[: self.beam]
            saved = float(a[ix].sum())
            step = np.zeros(len(a))
            for j in ix:
                step[NEIGHBORS[j]] += a[j] / (saved * DEGREE[j])
        prior = (
            step * (1 - self.reset - self.stay) + self.reset / len(a) + self.stay * a
        )
        self.retained = saved
        self.ids = np.flatnonzero(prior > 0) if not self.literal else np.arange(len(a))
        self.post = _posterior(likelihood(x, y, self.ids, self.noise), prior[self.ids])
        return self

    @property
    def rule(self):
        i, o = np.unravel_index(self.post.argmax(), self.post.shape)
        return np.r_[BANK[self.ids[i]], 1 - 2 * o]

    def predict_proba(self, x):
        w = self.post[:, 0] - self.post[:, 1]
        return np.clip(0.5 + 0.5 * _contract(x, self.ids, w), 0.0, 1.0)

    def predict(self, x):
        return np.where(self.predict_proba(x) >= 0.5, 1, -1)
