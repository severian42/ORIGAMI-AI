"""Receivers for a letter-scored decoder. All supervised fits use fit rows only."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .train import aligned, loss
from .receiver import center, inverse

# Break development ties in favor of the order mean and then simpler alternatives.
SIMPLE = ("mean", "first", "plain", "simple_mix")
CANDIDATES = SIMPLE + ("contrast", "mix")


def ridge(x, y):
    """Dual ridge with a common penalty per average squared feature direction."""
    gram = x @ x.T
    reg = 0.03 * np.trace(gram) / x.shape[1]
    if reg <= 1e-12:
        raise ValueError("No variation in calibration states")
    return x.T @ np.linalg.solve(gram + reg * np.eye(len(x)), y)


def fit_parts(h, y):
    n, k, d = h.shape
    # The single-state baseline has an intercept. It can use item main effects.
    x = h[:, 0]
    offset = x.mean(0)
    labels = center(np.eye(k)[y])
    plain = ridge(x - offset, labels - labels.mean(0))
    bias = labels.mean(0) - offset @ plain
    # Contrast removes every additive vector shared by all orders of one question.
    delta = center(h, 1).reshape(-1, d)
    moved = (y[:, None] - np.arange(k)) % k
    contrast = ridge(delta, center(np.eye(k)[moved.reshape(-1)]))
    return plain, bias, contrast


def features(h, head, plain, bias, contrast):
    raw = aligned(h @ head.T)
    return np.stack(
        (
            center(raw.mean(1)),
            center(raw[:, 0]),
            center(h[:, 0] @ plain + bias),
            center(aligned(center(h, 1) @ contrast).mean(1)),
        ),
        axis=2,
    )


def fit_mix(f, y):
    """Fit four or three scalar score weights by regularized multinomial likelihood."""
    n, k, d = f.shape
    scale = np.sqrt(np.mean(f**2, axis=(0, 1)) + 1.0e-8)
    a = f / scale
    coef = np.zeros(d)
    target = np.eye(k)[y]

    def value(beta):
        return loss(a @ beta, y) + 0.025 * float(beta @ beta)

    for _ in range(25):
        z = a @ coef
        p = np.exp(z - np.logaddexp.reduce(z, axis=1, keepdims=True))
        grad = np.einsum("nk,nkd->d", p - target, a) / n + 0.05 * coef
        diff = a - (p[:, :, None] * a).sum(1, keepdims=True)
        hess = np.einsum("nk,nki,nkj->ij", p, diff, diff) / n + 0.05 * np.eye(d)
        step = np.linalg.solve(hess, grad)
        if np.linalg.norm(step) < 1e-9:
            break
        rate = 1.0
        while rate > 1.0e-7 and value(coef - rate * step) > value(coef):
            rate *= 0.5
        coef -= rate * step
    return coef / scale


def choose(counts, allowed):
    """A challenger must correct at least two net development questions."""
    method = max(allowed, key=counts.get)
    return method if counts[method] >= counts["mean"] + 2 else "mean"


@dataclass
class PanelReceiver:
    head: np.ndarray
    plain: np.ndarray
    bias: np.ndarray
    contrast: np.ndarray
    simple_mix: np.ndarray
    mix: np.ndarray
    policy: str = "mean"

    def scores(self, h):
        h = np.asarray(h, dtype=float)
        if h.ndim != 3 or h.shape[1:] != self.head.shape or not np.isfinite(h).all():
            raise ValueError("Hidden states must match the receiver interface")
        f = features(h, self.head, self.plain, self.bias, self.contrast)
        return dict(
            mean=f[:, :, 0],
            first=f[:, :, 1],
            plain=f[:, :, 2],
            contrast=f[:, :, 3],
            simple_mix=f[:, :, :3] @ self.simple_mix,
            mix=f @ self.mix,
        )

    def interventions(self, h, request, seed):
        """Compare a feasible inverse to its direct score, matched reverse and wrong item."""
        h = np.asarray(h, dtype=float)[:, 0]
        edited, scale = inverse(h, self.head, request)
        delta = edited - h
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(h))
        shuffle = np.empty(len(h), dtype=int)
        shuffle[order] = np.roll(order, 1)
        if len(h) < 2:
            raise ValueError("Shuffle needs at least two items")
        wrong = delta[shuffle]
        norm = np.linalg.norm(delta, axis=1)
        wrong = (
            wrong * (norm / np.maximum(np.linalg.norm(wrong, axis=1), 1e-15))[:, None]
        )
        moved = edited @ self.head.T
        if not np.allclose(
            center(moved),
            center(h @ self.head.T) * (1 - scale[:, None])
            + center(request) * scale[:, None],
            atol=1e-7,
        ):
            raise ArithmeticError("Projection residual outside tolerance")
        stats = dict(
            clipped=int((scale < 1).sum()),
            mean_relative_change=float(
                np.mean(norm / np.maximum(np.linalg.norm(h, axis=1), 1e-15))
            ),
            direct_agreement=int(np.sum(request.argmax(1) == moved.argmax(1))),
        )
        return (
            dict(
                inverse=moved,
                reverse=(h - delta) @ self.head.T,
                shuffled=(h + wrong) @ self.head.T,
            ),
            stats,
        )

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez(f, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        data["policy"] = str(data["policy"].item())
        if data["policy"] not in CANDIDATES:
            raise ValueError("Unknown policy")
        return cls(**data)


def fit_receiver(h, y, dev, truth, head, seed):
    h, head = np.asarray(h, float), np.asarray(head, float)
    if (
        h.ndim != 3
        or len(h) < 8
        or h.shape[1:] != head.shape
        or not np.isfinite(h).all()
        or not np.isfinite(head).all()
        or len(dev) < 2
    ):
        raise ValueError("Bad fitting states")
    n, k, d = h.shape
    for x, labels in [(h, y), (dev, truth)]:
        if (
            labels.shape != (len(x),)
            or labels.dtype.kind not in "iu"
            or not np.all((labels >= 0) & (labels < k))
        ):
            raise ValueError("Incompatible labels")
    # Cross-fit downstream score weights. The backbone has already trained on these rows.
    f = np.empty((n, k, 4))
    for test in np.array_split(np.random.default_rng(seed).permutation(n), 4):
        keep = np.ones(n, bool)
        keep[test] = False
        f[test] = features(h[test], head, *fit_parts(h[keep], y[keep]))
    rx = PanelReceiver(head, *fit_parts(h, y), fit_mix(f[:, :, :3], y), fit_mix(f, y))
    scores = rx.scores(dev)
    counts = {key: int(np.sum(s.argmax(1) == truth)) for key, s in scores.items()}
    rx.policy = choose(counts, CANDIDATES)
    return rx, dict(
        dev=counts,
        n=len(dev),
        policy=rx.policy,
        simple=choose(counts, SIMPLE),
        weights=rx.mix.tolist(),
        simple_weights=rx.simple_mix.tolist(),
    )
