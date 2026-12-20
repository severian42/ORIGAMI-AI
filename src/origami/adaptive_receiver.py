"""Opt-in action forecasts from evidence and language-model response profiles.

Columns 0,1,2 always correspond to trust, retrieve and reconstruct.
The caller, never the receiver, holds target IDs. The first axis is examples.
"""

import numpy as np

ACTIONS = ("trust", "retrieve", "reconstruct")


def centered(x):
    """Exact two-way interaction for the first two axes after the group index."""
    return (
        x
        - x.mean(1, keepdims=True)
        - x.mean(2, keepdims=True)
        + x.mean((1, 2), keepdims=True)
    )


def profile(x, p):
    """Reexpress four means as main effects and an interaction with no new observations.

    x[g,i,j,k,l] is the response to word l proposed for headline k, under
    prompt (i,j). Use head k and the highest marginal source of k as focal cell.
    """
    n = len(p)
    if x.shape[:4] != (n, 4, 4, 4) or p.shape != (n, 4, 4):
        raise ValueError("invalid response panel")
    b = np.arange(n)[:, None]
    i = np.arange(4)[None, :]
    j = p.argmax(-1)
    z = x[b, i, j, i]
    row = x.mean(2)[b, i, i]
    col = x.mean(1)[b, j, i]
    grand = x.mean((1, 2))
    raw = np.stack([z, row, col, grand], 2)
    rel = np.stack([z, z - row, z - col, z - row - col + grand], 2)
    # Express the same four statistics in differences relative to open generation.
    if x.shape[-1] >= 3:
        rel = rel.copy()
        rel[:, :, :, :2] -= rel[:, :, :, 2:3]
    return raw.reshape(n * 4, -1), rel.reshape(n * 4, -1)


def features(a, table, resp, ll, lex, docs, variant):
    """Produce aligned raw and contrast controls from the same measurements."""
    p = table["p"]
    local = table["local"]
    g = len(p)
    n = 4 * g
    b = np.arange(g)[:, None]
    i = np.arange(4)[None, :]
    j = p.argmax(2)
    ids = a["ids"]
    conf = a["conf"]
    cr = a["cross"]
    if ids.shape != (n, 4):
        raise ValueError("bad proposals")
    probs = p.reshape(n, 4)
    sortedp = np.sort(probs)
    selected = table["ids"]
    meta = table["native"]
    same = ids[:, :, None] == ids[:, None, :]
    c = [
        conf,
        cr,
        same[(slice(None),) + np.triu_indices(4, 1)],
        sortedp[:, 2:],
        local[b, i, j],
        (probs**2).sum(-1),
    ]

    def cat(v):
        return np.concatenate([t.reshape(n, -1) for t in v], 1).astype("f")

    if variant == "confidence":
        return cat(c)
    duplicate = (docs[:, None, :, :] == docs[:, :, None, :]).all(-1).sum((1, 2)) > 4
    c.extend(
        [
            np.repeat(duplicate, 4),
            np.repeat(np.mean(p.max(2), 1), 4),
            local.max(-1),
            local[b, i, j] - p.max(2),
            lex[b, i, j],
            ll[b, i, j],
            ll.std(2),
            lex.max(2),
            meta[:, 0, 23],
        ]
    )
    # Include word source membership, position, casing and repeated occurrence.
    for k in range(3):
        hits = (selected == ids[:, k, None]) & (meta[:, :, 8] > 0)
        c.append(meta[np.arange(n), hits.argmax(1), :24] * hits.any(1)[:, None])
    common = cat(c)
    if variant == "common":
        return common
    extra = np.broadcast_to(
        np.stack([ll, lex], -1)[:, :, :, None, :], (*resp.shape[:4], 2)
    )
    raw, rel = profile(np.concatenate([resp, extra], -1), p)
    # All 16 word-response cells are available to both arms, aligned to
    # the focal headline and candidate source. Compare evidence uncertainty
    # before or after removing additive effects and the open answer.
    yy = np.arange(4)
    rows = (i[:, :, None] + yy) % 4
    cols = (j[:, :, None] + yy) % 4
    cell = resp[
        b[:, :, None, None],
        rows[:, :, :, None],
        cols[:, :, None, :],
        i[:, :, None, None],
    ]
    common = cat([common, cell])

    def spread(x):
        r = x[b, i, :, i]
        avg = (r * p[..., None]).sum(2)
        sd = np.sqrt(((r - avg[:, :, None]) ** 2 * p[..., None]).sum(2))
        return cat([avg, sd, r.min(2), r.max(2)])

    contrast = centered(resp)
    contrast[:, :, :, :, :2] -= contrast[:, :, :, :, 2:3]
    raw = cat([raw, spread(resp)])
    rel = cat([rel, spread(contrast)])
    if variant == "raw":
        return cat([common, raw])
    if variant == "orig":
        return cat([common, rel])
    if variant == "shuffle":
        return cat([common, np.roll(rel.reshape(g, 4, -1), 1, axis=1)])
    if variant == "rotate":
        q = np.linalg.qr(np.random.default_rng(2919).normal(size=(raw.shape[1],) * 2))[
            0
        ]
        return cat([common, raw @ q])
    raise ValueError("unknown measurement basis")


def choose(values):
    """Resolve an exact tie in favor of open reconstruction."""
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite action forecasts")
    return 2 - values[:, ::-1].argmax(1)


class AdaptiveReceiver:
    """Fit only on out-of-fold outcomes. Outputs estimate action-specific success."""

    def __init__(self, kind, parameter, seed):
        self.kind = kind
        self.parameter = parameter
        self.seed = seed

    def fit(self, x, y):
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.linear_model import Ridge, LogisticRegression

        if y.shape != (len(x), 3) or not np.isfinite(x).all():
            raise ValueError("bad training panel")
        self.mean = x.mean(0, dtype="d")
        self.std = x.std(0, dtype="d").clip(0.0001)
        z = self.standard(x)
        if self.kind == "trees":
            self.model = ExtraTreesRegressor(
                n_estimators=64,
                min_samples_leaf=self.parameter,
                max_features=0.35,
                random_state=self.seed,
                n_jobs=1,
            ).fit(z, y)
        elif self.kind == "ridge":
            self.model = Ridge(alpha=self.parameter).fit(z, y)
        elif self.kind == "logit":
            self.model = [
                LogisticRegression(
                    C=self.parameter, max_iter=400, tol=1.0e-5, random_state=self.seed
                ).fit(z, u)
                for u in y.T
            ]
        else:
            raise ValueError("unknown learner")
        return self

    def standard(self, x):
        return np.clip((x - self.mean) / self.std, -8, 8)

    def predict(self, x):
        z = self.standard(x)
        if self.kind == "logit":
            return np.stack([m.predict_proba(z)[:, 1] for m in self.model], 1)
        return self.model.predict(z).clip(0, 1)


class AdvantageReceiver:
    """Estimate P(the action changes correctness) times signed conditional win rate.

    Optionally append regularized supervised cross-view directions. Each training
    fold must contain both wins and losses. The controller never observes them at test.
    """

    def __init__(self, kind, parameter, seed):
        self.kind, self.C, self.seed = kind, parameter, seed

    def standard(self, x):
        return np.clip((x - self.mean) / self.sd, -8, 8)

    def augment(self, z):
        if not self.directions:
            return z
        a, b = z[:, : self.cut], z[:, self.cut :]
        return np.column_stack(
            [z] + [np.clip((a @ u) * (b @ v), -6, 6) for u, v in self.directions]
        )

    def fit(self, x, y):
        from sklearn.linear_model import LogisticRegression

        self.mean = x.mean(0, dtype="d")
        self.sd = x.std(0, dtype="d").clip(0.0001)
        z = self.standard(x)
        self.cut = 34 if z.shape[1] > 34 else 12
        self.directions = []
        if self.kind.startswith("cross"):
            r = int(self.kind[5:])
            a, b = z[:, : self.cut], z[:, self.cut :]

            def whiten(t):
                d, u = np.linalg.eigh(t.T @ t / len(t))
                return (u / np.sqrt(d.clip(0) + 0.5)) @ u.T

            l, h = whiten(a), whiten(b)
            for k in (0, 1):
                d = y[:, k] - y[:, 2]
                u, s, vt = np.linalg.svd(
                    l @ ((a.T * (d - d.mean())) @ b) @ h / len(y), full_matrices=False
                )
                self.directions.append((l @ u[:, :r], h @ vt[:r].T))
        z = self.augment(z)

        def fit(t, a):
            return LogisticRegression(
                C=self.C, max_iter=400, random_state=self.seed, tol=1.0e-5
            ).fit(t, a)

        self.base = fit(z, y[:, 2])
        self.pairs = []
        for k in (0, 1):
            delta = y[:, k] - y[:, 2]
            changes = delta != 0
            self.pairs.append((fit(z, changes), fit(z[changes], delta[changes] > 0)))
        return self

    def predict(self, x):
        z = self.augment(self.standard(x))
        score = lambda m: m.predict_proba(z)[:, 1]
        base = score(self.base)
        return np.column_stack(
            [base + score(p) * (2 * score(q) - 1) for p, q in self.pairs] + [base]
        ).clip(0, 1)


def learner(kind, param, seed):
    cls = (
        AdvantageReceiver
        if kind == "pair" or kind.startswith("cross")
        else AdaptiveReceiver
    )
    return cls(kind, param, seed)
