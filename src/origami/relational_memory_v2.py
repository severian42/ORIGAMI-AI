"""Online four-symbol memory. Topic and context are different latent variables.

Question indices are base-four masks. Coordinate 0 is constant and 1,2,3
are the three nontrivial binary characters. A context permutes category
codes before they are read. No changes or correct topics are supplied.
"""

from itertools import permutations, product
import numpy as np

Z = np.array(list(product(range(4), repeat=4)))
PERM = np.array(list(permutations(range(4))))
POW = np.array([64, 16, 4, 1])
CODES = PERM[:, Z] @ POW
H = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
W = np.prod(H[Z[:, None, :], Z[None, :, :]], axis=-1).astype(float)
BANK = np.flatnonzero((Z != 0).sum(1) >= 3)
# LOOKUP[q,c,z] stores the noiseless binary relation for a literal state.
LOOKUP = W[:, CODES].astype(np.int8)
IND = np.eye(4)[Z].reshape(256, 16)
TARGET = W[BANK].copy()
XOR = np.bitwise_xor.outer(np.arange(256), BANK)


def _normalize(p):
    return p / p.sum()


def _joint(x):
    return x[0, Z[:, 0]] * x[1, Z[:, 1]] * x[2, Z[:, 2]] * x[3, Z[:, 3]]


def _entropy(p):
    return -(p * np.log(np.maximum(p, 1e-100))).sum(-1)


def _ids(ids):
    i = np.asarray(ids)
    if (
        i.ndim != 1
        or len(i) == 0
        or i.dtype.kind not in "iu"
        or i.min() < 0
        or i.max() >= 256
    ):
        raise ValueError("expected a nonempty vector of question indices in 0..255")
    return i


def _mapped(p):
    return np.bincount(CODES.ravel(), weights=p.ravel(), minlength=256)


class RelationalMemoryV2:
    """Exact finite filter, including posterior switch probability over a recent window.

    begin() accepts four topic distributions for new texts, retaining context.
    forecast() precedes ask() and observe(). The instrument may also supply
    an externally selected question to observe(). An alarm never forces a reset.
    """

    def __init__(
        self,
        *,
        hazard=0.025,
        noise=0.10,
        policy="risk",
        window=6,
        projection="joint",
        engine="walsh"
    ):
        if not (
            0 <= hazard <= 1
            and 0 < noise < 0.5
            and isinstance(window, int)
            and window > 0
        ):
            raise ValueError("invalid channel")
        if projection not in ("joint", "fixed", "independent") or engine not in (
            "walsh",
            "literal",
        ):
            raise ValueError("invalid inference mode")
        self.hazard = hazard
        self.alpha = 1 - 2 * noise
        self.policy = policy
        self.projection = projection
        self.engine = engine
        self.window = window
        self.age = np.zeros((window, 24, 1))
        self.p = np.ones((24, 1)) / 24
        self.count = 0
        self.active = False

    def begin(self, topics):
        x = np.asarray(topics, float)
        if (
            x.shape != (4, 4)
            or np.any(x < 0)
            or not np.isfinite(x).all()
            or not np.allclose(x.sum(1), 1)
        ):
            raise ValueError("expected a 4x4 probability table")
        self.base = _normalize(_joint(x))
        self.p = self.p.sum(1, keepdims=True) * self.base
        self.age = self.age.sum(2, keepdims=True) * self.base
        self.active = True
        self._prepare()
        return self

    def _prepare(self):
        # Predict one step forward. Transition excludes staying on a true switch.
        h = self.hazard if self.count else 0.0
        self.sw = h / 23 * (self.p.sum(0) - self.p)
        self.pred = (1 - h) * self.p + self.sw
        self.m = None

    def _check(self):
        if not self.active:
            raise RuntimeError("begin a quartet first")

    def _moments(self):
        self._check()
        if self.m is None:
            self.m = W @ _mapped(self.pred)
        return self.m

    def forecast(self, ids):
        """Clean probability before seeing feedback."""
        ids = _ids(ids)
        self._check()
        if self.engine == "literal":
            v = LOOKUP[ids].reshape(len(ids), -1) @ self.pred.ravel()
        else:
            v = self._moments()[ids]
        return np.clip(0.5 + 0.5 * np.where(abs(v) <= 1e-12, 0.0, v), 0, 1)

    @property
    def topics(self):
        self._check()
        return (self.p.sum(0) @ IND).reshape(4, 4)

    @property
    def context(self):
        return self.p.sum(1)

    @property
    def change(self):
        return float(self.age.sum())

    def _literal(self, ids):
        # Conventional two-outcome enumeration, no character closure identity.
        s = LOOKUP[ids].reshape(len(ids), -1)
        value = np.zeros(len(ids))
        for answer in (-1, 1):
            branch = 0.5 * (1 + answer * self.alpha * s) * self.pred.ravel()
            mass = branch.sum(1)
            post = (branch / mass[:, None]).reshape(len(ids), 24, 256)
            topics = (post.sum(1) @ IND).reshape(-1, 4, 4)
            future = np.stack([_mapped(r) for r in post]) @ TARGET.T
            value += (
                mass * (topics.max(-1).mean(1) + 0.5 + 0.5 * abs(future).mean(1)) * 0.5
            )
        return value

    def values(self, ids):
        ids = _ids(ids)
        self._check()
        if self.policy == "direct":
            return self._literal(ids)
        m = self._moments()
        a = self.alpha
        if self.policy == "random":
            return np.zeros(len(ids))
        if self.policy == "entropy":
            return -abs(m[ids])
        # Cross moments between candidate answers and topic indicators.
        joint = LOOKUP[ids]
        w = np.einsum("qcz,cz->qz", joint, self.pred) @ IND
        r = self.pred.sum(0) @ IND
        if self.policy in ("topic_mi", "context_mi"):
            if self.policy == "context_mi":
                w = np.einsum("qcz,cz->qc", joint, self.pred)
                r = self.pred.sum(1)
            prob = 0.5 + 0.5 * a * m[ids]

            def weighted(sign, p):
                v = np.maximum(0.5 * (r + sign * a * w) / p[:, None], 0)
                return p * _entropy(v)

            return -weighted(1, prob) - weighted(-1, 1 - prob)
        # Cross moments for other routes are indexed by XOR of character masks.
        t = m[BANK]
        u = (
            (W[ids] * _mapped(self.pred)) @ TARGET.T
            if self.policy == "covariance"
            else m[XOR[ids]]
        )
        if self.policy == "brier":
            z = ((w - m[ids, None] * r) ** 2).sum(1) / 4
            f = ((u - m[ids, None] * t) ** 2).mean(1) / 4
            return a * a * (z + f) / (1 - a * a * m[ids] ** 2)
        if self.policy not in ("risk", "topic", "route", "covariance"):
            raise ValueError("unknown acquisition policy")
        # Expected maximum for each outcome. Branch probability cancels normalization.
        sym = (
            sum((r + s * a * w).reshape(-1, 4, 4).max(-1).mean(1) for s in (-1, 1))
            * 0.5
        )
        rel = 0.5 + 0.5 * np.maximum(abs(t), a * abs(u)).mean(1)
        if self.policy == "topic":
            return sym
        if self.policy == "route":
            return rel
        return (sym + rel) * 0.5

    def ask(self, ids):
        """Choose from an externally supplied list in random tie-breaking order."""
        ids = _ids(ids)
        scores = self.values(ids)
        return int(ids[np.argmax(scores >= scores.max() - 1e-11)])

    def observe(self, q, answer):
        self._check()
        if (
            not isinstance(q, (int, np.integer))
            or not 0 <= q < 256
            or answer not in (-1, 1)
        ):
            raise ValueError("expected a question index and signed answer")
        f = 1 + self.alpha * answer * LOOKUP[q]
        r = self.pred * f
        den = r.sum()
        self.p = r / den
        self.age[1:] = self.age[:-1] * ((1 - self.hazard) / den * f)
        self.age[0] = self.sw * f / den
        self.count += 1
        if self.projection != "joint":
            # Forget correlations after each observation while retaining the context marginal.
            z = self.base if self.projection == "fixed" else _joint(self.topics)
            self.p = self.context[:, None] * z
            self.age = self.age.sum(-1, keepdims=True) * z
        self._prepare()
        return self
