"""Mastery checks and directional losses for reversible relational skills."""

from dataclasses import dataclass
import math
import numpy as np


def _inverse(inverse, n):
    m = np.asarray(inverse)
    if (
        m.shape != (n,)
        or m.dtype.kind not in "iu"
        or sorted(m.tolist()) != list(range(n))
        or not np.array_equal(m[m], np.arange(n))
    ):
        raise ValueError("Reversal must be an involution of the class indices")
    return m.astype(np.int32)


def reciprocal_loss(scores, targets, inverse, *, backend):
    """Upper bound both directed cross-entropies with one worst margin per competitor.

    scores: [pair, orientation, class]. targets: class index of each forward prompt.
    The reversed target is determined by the supplied involution.
    """
    if (
        scores.ndim != 3
        or scores.shape[1] != 2
        or not len(scores)
        or scores.shape[-1] < 2
        or targets.shape != (len(scores),)
    ):
        raise ValueError("Use two directions and a single target per pair")
    inv = _inverse(inverse, scores.shape[-1])
    if backend == "mlx":
        import mlx.core as xp

        if targets.dtype not in (xp.int32, xp.int64, xp.uint32) or not xp.issubdtype(
            scores.dtype, xp.floating
        ):
            raise ValueError("Use floating scores and integer class labels")
        index = xp.array(inv)
        rows = xp.arange(len(scores))
        z = scores.astype(xp.float32)
    elif backend in ("hf", "torch"):
        import torch as xp

        if targets.dtype not in (xp.int32, xp.int64) or not scores.is_floating_point():
            raise ValueError("Use floating scores and integer class labels")
        index = xp.tensor(inv, device=scores.device, dtype=xp.long)
        rows = xp.arange(len(scores), device=scores.device)
        z = scores.float()
    else:
        raise ValueError("Use mlx or hf")
    if ((targets < 0) | (targets >= scores.shape[-1])).any().item():
        raise ValueError("Class index out of range")
    f = z[:, 0]
    b = z[:, 1, :][:, index]
    a = f - f[rows, targets][:, None]
    c = b - b[rows, targets][:, None]
    worst = xp.maximum(a, c)
    if backend == "mlx":
        return xp.logsumexp(worst, axis=-1).mean()
    return xp.logsumexp(worst, dim=-1).mean()


@dataclass(frozen=True)
class MasteryGate:
    """Separate repeated acquisition of a teaching vocabulary from language transfer."""

    acquisition: float = 0.95
    transfer: float = 0.75
    patience: int = 2

    def __post_init__(self):
        if (
            not all(
                type(x) in (int, float) and 0 < x <= 1
                for x in (self.acquisition, self.transfer)
            )
            or type(self.patience) != int
            or not 1 <= self.patience <= 100
        ):
            raise ValueError("Invalid mastery thresholds")

    def observe(self, history):
        """Decide on the latest checkpoint only, without granting credit for a prior peak."""
        if not history:
            raise ValueError("Missing training history")
        start = history[-self.patience :]
        passed = len(start) == self.patience
        transferable = passed
        rank = None
        for i, r in enumerate(start):
            if (
                i
                and ("epoch" in r or "epoch" in start[i - 1])
                and (
                    "epoch" not in r
                    or "epoch" not in start[i - 1]
                    or r["epoch"] != start[i - 1]["epoch"] + 1
                )
            ):
                raise ValueError("Use consecutive checkpoints")
            for key in ("train", "dev"):
                p = r[key]
                if any(type(p[k]) != int for k in ("n", "pairs", "correct")) or not (
                    p["n"] == start[0][key]["n"] > 0
                    and 0 <= 2 * p["pairs"] <= p["correct"] <= p["n"] + p["pairs"]
                ):
                    raise ValueError("Inconsistent paired counts")
            tr, d = r["train"], r["dev"]
            if not math.isfinite(d["weak"]) or d["weak"] < 0:
                raise ValueError("Invalid loss")
            passed = passed and tr["pairs"] >= self.acquisition * tr["n"]
            transferable = transferable and d["pairs"] >= self.transfer * d["n"]
            rank = (
                d["pairs"] / d["n"],
                d["correct"] / d["n"],
                tr["pairs"] / tr["n"],
                -d["weak"],
            )
        level = 0 if not passed else 2 if transferable else 1
        return dict(
            level=level,
            action=("rehearse", "compose_known", "compose_new")[level],
            rank=(level, *rank),
        )

    def select(self, history):
        """Replay the gate. Return a zero-based checkpoint and its decision. Ties stay early."""
        if not history:
            raise ValueError("Missing training history")
        options = (
            (j, self.observe(history[max(0, j + 1 - self.patience) : j + 1]))
            for j in range(len(history))
        )
        return max(options, key=lambda rec: rec[1]["rank"])

    def advance(
        self,
        history,
        session,
        verify,
        *,
        budget,
        novel=False,
        protected_losses=0,
        policy="minimax",
    ):
        """Review compositions only for a supported vocabulary with no observed protected losses."""
        if type(novel) != bool or type(protected_losses) != int or protected_losses < 0:
            raise ValueError("Invalid transfer or retention evidence")
        state = self.observe(history)
        before = len(session.trace)
        if session.blocked:
            action = "contradiction"
        elif protected_losses:
            action = "preserve"
        elif state["level"] == 0:
            action = "rehearse"
        elif novel and state["level"] < 2:
            action = "review_wording"
        else:
            session.teach(verify, budget=budget, policy=policy)
            action = (
                "contradiction"
                if session.blocked
                else ("ready" if session.resolved else "review_relation")
            )
        return dict(
            action=action,
            reviews=len(session.trace) - before,
            remaining=session.remaining,
        )


def _pairs(pairs):
    inverse = {}
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("Mastery requires paired lessons")
        a, b = pair
        for source, target in ((a, b), (b, a)):
            x = source[2]
            if x == target[2] or inverse.setdefault(x, target[2]) != target[2]:
                raise ValueError("Every answer needs exactly one distinct reverse")
    if not 2 <= len(inverse) <= 128:
        raise ValueError("Use 2–128 reversible labels")
    return inverse


class Reversal:
    """Compile a globally consistent class/token map from the teaching pairs only."""

    def __init__(self, pairs):
        inverse = _pairs(pairs)
        ids = {}
        for group in pairs:
            for _, tokens, answer, _ in group:
                if ids.setdefault(answer, tokens[0]) != tokens[0]:
                    raise ValueError("Each answer requires a stable first token")
        if len(set(ids.values())) != len(ids):
            raise ValueError("Mastery requires distinct first tokens")
        self.index = {key: i for i, key in enumerate(ids)}
        self.ids = list(ids.values())
        self.inverse = [self.index[inverse[k]] for k in ids]

    def loss(self, z, batch, backend):
        labels = [self.index[r[2]] for r in batch[::2]]
        if backend == "mlx":
            import mlx.core as mx

            scores = z[:, 0, mx.array(self.ids)]
            targets = mx.array(labels)
        else:
            import torch

            scores = z[:, 0, self.ids]
            targets = torch.tensor(labels, device=z.device)
        return reciprocal_loss(
            scores.reshape(-1, 2, len(self.ids)), targets, self.inverse, backend=backend
        )


def receiver_action(trained, development):
    if trained["both"] * 20 < trained["pairs"] * 19:
        return "rehearse"
    if (
        development["pairs"] == 0
        or development["pairs"] * 2 != development["n"]
        or development["both"] * 4 < development["pairs"] * 3
    ):
        return "compose_known"
    return "compose_new"


class MasterySchedule:
    """Choose the next equal-length rehearsal sweep from measured reciprocal errors."""

    def __init__(self, stages, *, threshold=0.95, review=0.25, seed=42):
        import random

        x = np.asarray(stages)
        if (
            x.ndim != 1
            or not 1 <= len(x) <= 4096
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or x.max() > 99
            or not 0 < threshold <= 1
            or not 0 <= review <= 0.5
            or type(seed) is not int
        ):
            raise ValueError(
                "Supply integer learning stages and a review share up to one half"
            )
        self._rng = random.Random(seed)
        self._stages = x.copy()
        self._uses = np.zeros(len(x), int)
        self._threshold = threshold
        self._limit = int(review * len(x))
        self._last = None

    @property
    def uses(self):
        return tuple(map(int, self._uses))

    @property
    def receipt(self):
        return None if self._last is None else dict(self._last)

    def sweep(self, margins=None):
        """First call is uniform. Then supply correct-minus-best-rival scores [pair,2]."""
        n = len(self._stages)
        if (self._last is None) != (margins is None):
            raise ValueError("Provide a fresh full measurement after every sweep")
        frontier = None
        reviews = []
        if margins is not None:
            z = np.asarray(margins, dtype=float)
            if z.shape != (n, 2) or not np.isfinite(z).all():
                raise ValueError("Need both directional margins for every pair")
            weak = z.min(1)
            for k in np.unique(self._stages):
                if (weak[self._stages == k] > 0).mean() < self._threshold:
                    frontier = int(k)
                    break
            if frontier is not None:
                debt = np.logaddexp(0, -weak) / (1 + self._uses)
                ids = np.flatnonzero((self._stages <= frontier) & (weak <= 0))
                reviews = sorted(
                    map(int, ids), key=lambda i: (-debt[i], self._rng.random())
                )[: self._limit]
        if not reviews:
            order = self._rng.sample(range(n), n)
        else:
            # Prioritize the least sampled groups for the guaranteed fraction.
            primary = sorted(
                range(n), key=lambda i: (self._uses[i], self._rng.random())
            )[: n - len(reviews)]
            order = primary + reviews
            self._rng.shuffle(order)
        self._uses += np.bincount(order, minlength=n)
        self._last = dict(
            frontier=frontier,
            reviews=len(reviews),
            distinct=len(set(order)),
            minimum=int(self._uses.min()),
            maximum=int(self._uses.max()),
        )
        return order


def reciprocal_readout(scores, inverse):
    """Pool float logits across inverse prompts. A tied decision yields two -1s.

    Returns one pair of class indices per prompt pair, the raw agreement mask
    and the minimum of the two directional margins for the pooled decision.
    Agreement alone cannot establish correctness.
    """
    z = np.asarray(scores)
    if (
        z.ndim != 3
        or z.shape[1] != 2
        or z.shape[2] < 2
        or not len(z)
        or z.dtype.kind != "f"
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected finite floating scores [pairs, 2, classes]")
    inv = _inverse(inverse, z.shape[-1])
    with np.errstate(over="raise", invalid="raise"):
        f = z[:, 0, :].astype(np.float64)
        b = z[:, 1, :][:, inv].astype(np.float64)
        total = f + b
        y = total.argmax(axis=1)
        take = np.arange(len(y))
        chosen = np.arange(z.shape[-1])[None, :] == y[:, None]

        def margin(q):
            return q[take, y] - np.where(chosen, -np.inf, q).max(1)

        floor = np.minimum(margin(f), margin(b))
        ids = np.stack([y, inv[y]], 1)
        tie = margin(total) <= 0
        ids[tie] = -1
        return dict(classes=ids, agree=(floor > 0) & ~tie, weak_margin=floor)
