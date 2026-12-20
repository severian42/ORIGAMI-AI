"""Forecast fixes and damage relative to a fixed answer, using only allowed signals."""

import numpy as np


def inputs(bank, info, stage="pre", candidate=None, confidence=None, logp=None):
    c = bank["choices"]
    n = len(c)
    eq = c[:, :, None] == c[:, None, :]
    parts = [bank["conf"], bank["cross"], eq[(slice(None),) + np.triu_indices(4, 1)]]
    if stage != "confidence":
        parts.append(info)
    if stage == "post":
        parts.extend([c == candidate[:, None], confidence, logp])
    elif stage not in ("confidence", "pre"):
        raise ValueError("unknown stage")
    return np.concatenate([x.reshape(n, -1) for x in parts], axis=1).astype(float)


def estimate(x, inc, candidate, y, C=0.02):
    from sklearn.linear_model import LogisticRegression

    mean = x.mean(0)
    sd = x.std(0).clip(0.0001)
    z = np.clip((x - mean) / sd, -6, 6)
    gain = (inc != y) & (candidate == y)
    loss = (inc == y) & (candidate != y)
    d = gain | loss

    def fit(z, target):
        if len(np.unique(target)) < 2:
            p = (target.sum() + 0.5) / (len(target) + 1)
            return np.r_[np.zeros(z.shape[1]), np.log(p / (1 - p))]
        f = LogisticRegression(C=C, max_iter=500).fit(z, target)
        return np.r_[f.coef_[0], f.intercept_[0]]

    return dict(mean=mean, sd=sd, coef=np.stack([fit(z, d), fit(z[d], gain[d])]))


def predict(params, x):
    z = np.clip((x - params["mean"]) / params["sd"], -6, 6)
    logits = np.column_stack([z, np.ones(len(z))]) @ params["coef"].T
    d, g = (1 / (1 + np.exp(-np.clip(logits, -500, 500)))).T
    return np.stack([d * g, d * (1 - g)], 1)


def accept(scores, penalty=1.0):
    if penalty is None:
        return np.zeros(scores.shape[:-1], bool)
    return scores[..., 0] > penalty * scores[..., 1]
