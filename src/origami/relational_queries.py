"""Adaptive questions on one-edit hypotheses, with explicit finite posterior."""

import numpy as np

if __package__:
    from .relational_memory import NEIGHBORS, moments, _contract
else:
    from relational_memory import NEIGHBORS, moments, _contract


def entropy(x):
    p = np.clip(x, 1.0e-14, 1 - 1.0e-14)
    return -p * np.log(p) - (1 - p) * np.log1p(-p)


def value(v, post, method):
    a = post.sum(1)
    w = post[:, 0] - post[:, 1]
    m = v @ w
    if method == "geometry":
        return np.square(v * a - m[:, None] * w).sum(1) / (4 * (1 - m * m))
    if method == "direct":
        # Independently recompute posterior mean squared energy for both outcomes.
        total = np.zeros(len(v))
        for sign in [-1, 1]:
            pos = (1 + sign * v) * post[:, 0] / 2
            neg = (1 - sign * v) * post[:, 1] / 2
            prob = (pos + neg).sum(1)
            total += prob * np.square((pos - neg) / prob[:, None]).sum(1)
        return (total - w @ w) / 4
    if method == "entropy":
        return entropy((1 + m) / 2)
    if method == "bald":
        return entropy((1 + m) / 2) - entropy((1 + v) / 2) @ a
    if method == "identify":
        return sum(
            np.maximum(
                ((1 + s * v) * post[:, 0]).max(1), ((1 - s * v) * post[:, 1]).max(1)
            )
            / 2
            for s in [-1, 1]
        )
    if method == "random":
        return np.zeros(len(m))
    raise ValueError(method)


class RelationalQuestions:
    """Ask one at a time. Pass only a single newly revealed answer to update()."""

    def __init__(self, memory, candidates, method="geometry"):
        self.ids = NEIGHBORS[int(memory.source.argmax())]
        self.v = (1 - 2 * memory.noise) * moments(candidates, self.ids)
        self.used = np.zeros(len(candidates), bool)
        self.post = np.full((len(self.ids), 2), 0.5 / len(self.ids))
        self.method = method

    def ask(self):
        if self.used.all():
            raise ValueError("no unused queries")
        score = value(self.v, self.post, self.method)
        score[self.used] = -np.inf
        return int(np.round(score, 12).argmax())

    def update(self, index, answer):
        if not 0 <= index < len(self.used) or self.used[index] or answer not in (-1, 1):
            raise ValueError("invalid or repeated observation")
        self.used[index] = True
        t = self.v[index] * answer
        self.post *= np.column_stack([1 + t, 1 - t])
        self.post /= self.post.sum()
        return self

    def predict_proba(self, x):
        return 0.5 + 0.5 * _contract(x, self.ids, self.post[:, 0] - self.post[:, 1])
