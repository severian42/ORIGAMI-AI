"""Counterfactual verification of a fixed word bank. No scoring labels are required.

A board contains observed token surprises for four (prefix, suffix) pairs in
the order 00,01,10,11. 00 is the intended completion. 1 selects a fixed foil.
"""

import numpy as np

POOLS = {
    "mixed": (0, 1, 2, 3, 8, 9),
    "beam": (0, 1, 2, 3, 4, 5),
    "wide": tuple(range(8)),
}


def decompose(board):
    if board.shape[-2] != 4:
        raise ValueError("need all four crossed responses")
    a, b, c, d = (board[..., i, :] for i in range(4))
    return np.stack((a, a - b, a - c, a - b - c + d), -2)


def score_features(data, mode="orig", pool="mixed"):
    """Input axes are batch, option, optional measurement axes."""
    sel = list(POOLS[pool])
    take = lambda k: data[k][:, sel]
    s = take("scores")
    n, h = s.shape[:2]
    rival = lambda x: x - x[:, :1]
    cat = lambda *v: np.concatenate([x.reshape(n, h, -1) for x in v], -1).astype("f")
    raw = take("basic")
    x = take("lex")
    common = cat(s, rival(s), s - s.max(1, keepdims=True), raw, x[:, :, 0])
    if mode == "prior":
        return common
    tail = x[:, :, 1]
    if mode == "wrong_tail":
        tail = take("wrongtail")
        mode = "tail"
    common = cat(common, tail, rival(tail))
    if mode == "tail":
        return common
    sm = -take("smol")
    lf = -take("lfm").squeeze(2)
    lens = np.asarray(data["length"]).reshape(-1)
    foil = np.roll(np.arange(n).reshape(-1, 4), -1, axis=1).ravel()
    if mode == "wrong":
        # Swap whole continuations within quartet. Smol 01 is now the own score.
        sm = sm[:, :, [1, 0, 3, 2]]
        lens = lens[foil]
        # The other candidate-specific native score is not measured, so a
        # matched negative control for suffix swaps uses only Smol channels.
        mode = "small"

    def channel(z):
        total = z.sum(-1)
        return cat(z, total, total / np.maximum(1, lens[:, None]), rival(total))

    length = np.broadcast_to(lens[:, None], (n, h))
    small = cat(common, length, channel(sm[:, :, 0]))
    if mode == "small":
        return small
    if mode == "native":
        return cat(common, length, channel(lf))
    if mode.startswith("small_"):
        base = small
        mode = mode[6:]
    else:
        base = cat(small, channel(lf), rival(lf - sm[:, :, 0]))
    if mode == "likelihood":
        return base
    # Use a foil only if both contexts exist. Retain all main responses.
    complete = ((lens > 0) & (lens[foil] > 0))[:, None, None, None]
    b = sm * complete
    common = cat(base, b)
    # Measure differences against the incumbent. For the fourth term this is
    # the candidate x prefix x suffix interaction, token by token.
    raw_delta = rival(b)
    delta = decompose(raw_delta)

    def flatten(v):
        return cat(v, v.sum(-1))

    if mode == "raw":
        return cat(common, flatten(raw_delta))
    if mode == "orig":
        return cat(common, flatten(delta))
    if mode == "placebo":
        return cat(common, flatten(delta[foil]))
    if mode == "rotate":
        q = np.linalg.qr(np.random.default_rng(3119).normal(size=(4, 4)))[0]
        return cat(common, flatten(np.einsum("ij,nbjt->nbit", q, raw_delta)))
    raise ValueError("unknown observation set")


def select(scores, margin=0.0, budget=None):
    """Use the top alternative only when it beats the incumbent by the cutoff."""
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("invalid score matrix")
    ii = np.arange(len(scores))
    j = scores[:, 1:].argmax(1) + 1
    delta = scores[ii, j] - scores[:, 0]
    if budget is None:
        change = delta > margin
    else:
        if not 0 <= budget <= len(scores):
            raise ValueError("invalid number of replacements")
        change = np.zeros(len(scores), bool)
        change[np.argsort(-delta, kind="stable")[:budget]] = True
    return np.where(change, j, 0), delta


class Verifier:
    """Regularized item scoring, conditional softmax, or nonlinear reranking."""

    def __init__(self, kind, parameter, seed=31101):
        self.kind = kind
        self.par = parameter
        self.seed = seed

    def scale(self, x):
        return np.clip((x - self.mean) / self.sd, -7.0, 7.0)

    def fit(self, x, hit):
        if (
            x.shape[:2] != hit.shape
            or (hit.sum(1) > 1).any()
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid bank")
        n, k, p = x.shape
        self.mean = x.mean((0, 1), dtype="d")
        self.sd = x.std((0, 1), dtype="d").clip(1.0e-4)
        z = self.scale(x)
        if self.kind == "softmax":
            from scipy.optimize import minimize
            from scipy.special import logsumexp

            # Exclude rows on which the whole bank failed for conditional ranking.
            mask = hit.any(1)
            a = z[mask]
            y = hit[mask]
            lam = 1.0 / self.par

            def objective(w):
                s = a @ w
                norm = logsumexp(s, axis=1)
                grad = np.exp(s - norm[:, None]) - y
                return (
                    norm.sum() - s[y].sum() + 0.5 * lam * (w @ w),
                    a.reshape(-1, p).T @ grad.ravel() + lam * w,
                )

            result = minimize(
                objective,
                np.zeros(p),
                method="L-BFGS-B",
                jac=True,
                options=dict(maxiter=350),
            )
            if not result.success:
                raise ArithmeticError(result.message)
            self.weight = result.x
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.ensemble import HistGradientBoostingClassifier

            if self.kind == "tree":
                self.model = HistGradientBoostingClassifier(
                    learning_rate=0.095,
                    max_leaf_nodes=self.par,
                    max_iter=65,
                    min_samples_leaf=50,
                    l2_regularization=3,
                    random_state=self.seed,
                    early_stopping=False,
                )
            elif self.kind == "logit":
                self.model = LogisticRegression(
                    C=self.par, max_iter=450, random_state=self.seed
                )
            else:
                raise ValueError("unknown learner")
            self.model.fit(z.reshape(-1, p), hit.ravel())
        return self

    def score(self, x):
        z = self.scale(x)
        if self.kind == "softmax":
            return z @ self.weight
        return self.model.decision_function(z.reshape(-1, z.shape[-1])).reshape(
            z.shape[:2]
        )
