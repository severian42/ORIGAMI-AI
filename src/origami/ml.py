"""Local multiclass regression task and real handwriting example."""

from __future__ import annotations
import numpy as np
from .core import batches


class Classifier:
    """Arrays for each split are (features, labels, source_or_skill_names)."""

    def __init__(self, train, probe, gate, test, *, lr=0.18):
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr
        self.data = {}
        for name, (x, y, s) in zip(
            ("train", "probe", "gate", "test"), (train, probe, gate, test)
        ):
            x = np.asarray(x, float)
            y = np.asarray(y)
            s = np.asarray(s, dtype=str)
            if (
                x.ndim != 2
                or not np.isfinite(x).all()
                or not len(x)
                or y.shape != s.shape
                or s.shape != (len(x),)
            ):
                raise ValueError(f"Invalid arrays for {name}")
            if name == "train":
                self.labels = np.unique(y)
                if self.labels.dtype.kind not in "iuUS" or len(self.labels) < 2:
                    raise ValueError("Use integer or string class labels")
                self.mean = x.mean(0)
                self.scale = np.maximum(x.std(0), 1.0e-5)
            if x.shape[1] != len(self.mean) or not np.isin(y, self.labels).all():
                raise ValueError("Unseen class or invalid feature count")
            z = np.c_[np.clip((x - self.mean) / self.scale, -5, 5), np.ones(len(x))]
            self.data[name] = (z, np.searchsorted(self.labels, y), s)
        self.sources = sorted(set(map(str, self.data["train"][2])))
        self.skills = sorted(set(map(str, self.data["probe"][2])))
        self.pool = [np.flatnonzero(self.data["train"][2] == k) for k in self.sources]
        self.sizes = list(map(len, self.pool))
        self.info = dict(
            model="Softmax regression",
            lr=lr,
            loss="NLL in nats per example",
            rows={k: len(v[0]) for k, v in self.data.items()},
        )

    def train(self, counts, steps, seed):
        x, y, _ = self.data["train"]
        W = np.zeros((x.shape[1], len(self.labels)))
        for batch in batches(counts, self.sizes, steps, seed):
            idx = [self.pool[s][j] for s, j in batch]
            a = x[idx]
            logits = a @ W
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(p)), y[idx]] -= 1
            W -= self.lr * (a.T @ p) / len(idx)
        self.W = W

    def evaluate(self, split):
        x, y, skills = self.data[split]
        logits = x @ self.W
        loss = np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(x)), y]
        return {str(k): float(loss[skills == k].mean()) for k in np.unique(skills)}

    def save(self, path):
        path.mkdir()
        np.savez(
            path / "classifier.npz",
            W=self.W,
            labels=self.labels,
            mean=self.mean,
            scale=self.scale,
        )


def predict(path, x):
    """Predict labels from an exported classifier.npz file."""
    with np.load(path, allow_pickle=False) as ck:
        z = np.clip((np.asarray(x) - ck["mean"]) / ck["scale"], -5, 5)
        return ck["labels"][(np.c_[z, np.ones(len(z))] @ ck["W"]).argmax(1)]


def digits(seed=42):
    """Split by digit class, define training sources by ink mass and skills by true digit."""
    from sklearn.datasets import load_digits

    X, Y = load_digits(return_X_y=True)
    rng = np.random.default_rng(seed)
    blocks = [[] for _ in range(4)]
    for y in range(10):
        a = rng.permutation(np.flatnonzero(Y == y))
        for target, part in zip(
            blocks, np.split(a, [int(len(a) * q) for q in (0.55, 0.70, 0.85)])
        ):
            target.extend(part)
    m = X.sum(1)
    cut = np.quantile(m[blocks[0]], [0.12, 0.5, 0.88])
    groups = np.array(["Light", "Medium light", "Medium dark", "Dark"])[
        np.digitize(m, cut)
    ]
    roles = np.array([f"Digit {i}" for i in Y])
    return Classifier(
        *[(X[b], Y[b], (roles if i else groups)[b]) for i, b in enumerate(blocks)]
    )
