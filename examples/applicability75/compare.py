"""Matched reads and operations, with controls selected only on development data."""

import re, hashlib
import numpy as np
from origami.evolve.applicability75 import (
    _train,
    _raw,
    _classify,
    _ridge,
    _roles,
    _normalize,
    _FLIP,
)
from lesson import TRAIN, DEV, PAIRS


def lexical(texts):
    a = np.zeros((len(texts), 8192), np.float32)
    for j, s in enumerate(texts):
        s = " " + s.lower() + " "
        words = s.split()
        for i in range(len(words)):
            for n in (1, 2):
                q = " ".join(words[i : i + n])
                a[
                    j,
                    int.from_bytes(
                        hashlib.blake2s(q.encode(), digest_size=4).digest(), "big"
                    )
                    % 4096,
                ] += 2.0
        for n in (3, 4, 5):
            for i in range(len(s) - n + 1):
                q = s[i : i + n]
                a[
                    j,
                    4096
                    + int.from_bytes(
                        hashlib.blake2s(q.encode(), digest_size=4).digest(), "big"
                    )
                    % 4096,
                ] += 1.0
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def conventional(x, t, r, a, roles, l2, mode):
    # One-pass and symmetry-augmented classifiers with identical endpoint information.
    mean, scale = _normalize(x)

    def design(f, h):
        f = (f - mean) / scale
        return np.column_stack([f, 2 * np.vstack((h, -h)), np.ones(len(f), np.float32)])

    X = design(x, r)
    Z = design(a, roles)
    y = np.r_[t, np.take(_FLIP, t)]
    if mode == "single":
        X, y = X[: len(t)], t
    w = _ridge(X, np.eye(6)[y], l2)
    scores, opposite = np.split(Z @ w, 2)
    if mode != "single":
        scores = (scores + opposite[:, _FLIP]) * 0.5
    return scores


def plain(scores, margin, signal):
    u = scores.argmax(1)
    s = np.sort(scores, axis=1)
    return np.where(
        (s[:, -1] - s[:, -2] <= margin)
        | ((u >= 4) & (np.abs(scores[:, 4] - scores[:, 5]) <= signal)),
        2,
        u,
    )


def policy_score(pred, truth):
    correct = int(np.sum(pred == truth))
    wrong = int(np.sum((pred != truth) & ~np.isin(pred, [2, 3])))
    return correct - 3 * wrong, correct, -wrong


def evaluate(swap, x, z, test, questions):
    y = np.array([PAIRS.index(a) for a in TRAIN.values()])
    v = np.array([PAIRS.index(a) for a in DEV.values()])
    roles = [_roles(list(g), swap) for g in (TRAIN, DEV, questions)]
    r, dev, b = roles
    bag = [lexical(list(q) + [swap(s) for s in q]) for q in (TRAIN, DEV, questions)]
    arms = {}

    def tune(name, candidates):
        score, cfg, predict = max(candidates, key=lambda item: item[0])
        p = predict()
        arms[name] = dict(dev=score, config=cfg, pred=p.tolist())

    def resize(t):
        return np.pad(t, ((0, 0), (0, 3)))

    for mode in ["single", "augmented", "lexical"]:
        if mode == "lexical":
            xx, zz, tt = map(resize, bag)
        else:
            xx, zz, tt = x, z, test
        candidates = []
        for l in (0.025, 0.25, 1.0, 3.0):
            vals = conventional(xx, y, r, zz, dev, l, mode)
            for m in (0, 0.05, 0.12, 0.2, 0.3):
                for c in (0, 0.1, 0.2, 0.3):
                    candidates.append(
                        (
                            policy_score(plain(vals, m, c), v),
                            (l, m, c),
                            lambda l=l, m=m, c=c: plain(
                                conventional(xx, y, r, tt, b, l, mode), m, c
                            ),
                        )
                    )
        tune(mode, candidates)
    for arm in ("paired", "no_context", "shuffled", "lexical_pair"):
        xx, zz, tt = map(resize, bag) if arm == "lexical_pair" else (x, z, test)
        rr, dv, bt = (np.zeros_like(a) for a in roles) if arm == "no_context" else roles
        target = np.random.default_rng(7557).permutation(y) if arm == "shuffled" else y
        candidates = []
        for l in (0.025, 0.25, 1.0, 3.0):
            w = _train(xx, target, l, rr)
            vals = _raw(w, zz, dv)
            for m in (0, 0.05, 0.12, 0.2, 0.3):
                for c in (0, 0.1, 0.2, 0.3):
                    candidates.append(
                        (
                            policy_score(_classify(*vals, m, c)[1], v),
                            (l, m, c),
                            lambda w=w, m=m, c=c: _classify(*_raw(w, tt, bt), m, c)[1],
                        )
                    )
        tune(arm, candidates)
    return arms
