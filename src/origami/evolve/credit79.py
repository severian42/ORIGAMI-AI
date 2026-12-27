"""Bounded counterfactual credit and single-attempt, verifier-gated repair."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from .artifacts import write_once
from .job import _key
from .temporal76 import _id


def _names(components):
    if (
        not isinstance(components, (list, tuple))
        or not 1 <= len(components) <= 5
        or len({_id(c).casefold() for c in components}) != len(components)
    ):
        raise ValueError("Supply one to five distinct, ordered repair names")
    return tuple(components)


def _subset(names, mask):
    return tuple(c for j, c in enumerate(names) if mask & (1 << j))


@dataclass(frozen=True)
class RepairCredit:
    """Minimal successful changes and components present in every sufficient repair."""

    status: str
    alternatives: tuple[tuple[str, ...], ...]
    necessary: tuple[str, ...]
    reversals: tuple[tuple[tuple[str, ...], str], ...]


def repair_credit(components, outcomes):
    """Use integer masks with bit j for components[j]. None means unmeasured."""
    names = _names(components)
    n = 1 << len(names)
    if (
        not isinstance(outcomes, (list, tuple))
        or len(outcomes) != n
        or any(v is not None and type(v) is not bool for v in outcomes)
    ):
        raise ValueError("Expected one Boolean or None per mask")
    if None in outcomes:
        return RepairCredit("incomplete", (), (), ())
    ok = [i for i, y in enumerate(outcomes) if y]
    if not ok:
        return RepairCredit("unresolved", (), (), ())
    least = [i for i in ok if not any(j != i and i & j == j for j in ok)]
    common = tuple(c for j, c in enumerate(names) if all(i & (1 << j) for i in least))
    losses = tuple(
        (_subset(names, i), c)
        for i in ok
        for j, c in enumerate(names)
        if not outcomes[i | (1 << j)]
    )
    status = (
        "preserve"
        if outcomes[0]
        else (
            "ambiguous"
            if len(least) > 1
            else "joint" if least[0].bit_count() > 1 else "single"
        )
    )
    return RepairCredit(status, tuple(_subset(names, i) for i in least), common, losses)


def _minimal(y):
    # A proper subset can succeed even if every one-step deletion fails.
    res = y.copy()
    for i in range(1, y.shape[1]):
        k = (i - 1) & i
        while True:
            res[:, i] &= ~y[:, k]
            if not k:
                break
            k = (k - 1) & i
    return res


def _features(values, width):
    x = np.asarray(values)
    if (
        x.ndim != 2
        or not 1 <= len(x) <= 65536
        or x.shape[1] != width
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or np.abs(x.astype(float)).max() > 1e8
    ):
        raise ValueError("Use a bounded finite trace matrix in feature order")
    return x.astype(np.float32)


def _labels(y, n, m):
    z = np.asarray(y)
    if z.shape != (n, m) or z.dtype.kind != "b":
        raise ValueError("Need complete Boolean verification profiles in mask order")
    return z


def _trees_fit(x, t, seed):
    try:
        from sklearn.ensemble import ExtraTreesRegressor
    except ImportError as exc:
        raise ImportError("Install origami-local[demo] for credit fitting") from exc
    fit = ExtraTreesRegressor(
        n_estimators=24,
        max_depth=8,
        min_samples_leaf=8,
        random_state=seed,
        n_jobs=1,
        max_features=1.0,
    )
    fit.fit(x, t)
    return [
        (
            v.tree_.children_left,
            v.tree_.children_right,
            v.tree_.feature,
            v.tree_.threshold,
            v.tree_.value[:, :, 0],
        )
        for v in fit.estimators_
    ]


def _run(trees, x):
    out = np.zeros((len(x), trees[0][4].shape[1]))
    rows = np.arange(len(x))
    for left, right, feature, threshold, values in trees:
        at = np.zeros(len(x), int)
        for _ in range(8):
            active = rows[left[at] >= 0]
            if not len(active):
                break
            j = at[active]
            at[active] = np.where(
                x[active, feature[j]] <= threshold[j], left[j], right[j]
            )
        if np.any(left[at] != -1):
            raise ValueError("Invalid tree depth")
        out += values[at]
    return out / len(trees)


def _choose(raw, cost, bonus, margin):
    success, small = np.split(raw, 2, axis=1)
    scores = success + bonus * small - cost
    scores[:, 0] += margin
    return scores.argmax(1)


def _tune(raw, t, cost, bonuses):
    best = None
    for bonus in bonuses:
        for gap in (0.0, 0.03, 0.1, 0.2, 0.4, 0.6, 1.0, 2.0):
            action = _choose(raw, cost, bonus, gap)
            hit = t[np.arange(len(t)), action]
            lost = int((t[:, 0] & ~hit).sum())
            gain = int((~t[:, 0] & hit).sum())
            minimal = int(_minimal(t)[np.arange(len(t)), action].sum())
            rank = (gain - 4 * lost, -lost, minimal, -float(cost[action].sum()))
            if best is None or rank > best[0]:
                best = rank, dict(bonus=bonus, margin=gap, gain=gain, lost=lost)
    return best[1]


def _audit(y, pred):
    ok = y[np.arange(len(y)), pred]
    previous = y[:, 0]
    return dict(
        total=len(y),
        before=int(previous.sum()),
        after=int(ok.sum()),
        gained=int((ok & ~previous).sum()),
        lost=int((previous & ~ok).sum()),
        attempted=int((pred != 0).sum()),
    )


class CreditPolicy:
    """Learn a model-specific repair policy from independently checked intervention tables.

    Inputs are application diagnostics collected before the proposed change.
    This proposes a bounded intervention. It cannot authorize or commit one.
    """

    def __init__(self, components, *, features, receiver, costs=None):
        self._names = _names(components)
        if (
            not isinstance(features, (list, tuple))
            or not 1 <= len(features) <= 256
            or len({_id(k).casefold() for k in features}) != len(features)
        ):
            raise ValueError("Expected distinct named trace columns")
        self._features = tuple(features)
        if costs is None:
            costs = [0.015] * len(self._names)
        if (
            not isinstance(costs, (tuple, list))
            or len(costs) != len(self._names)
            or any(type(c) not in (float, int) or not 0 <= c <= 1 for c in costs)
        ):
            raise ValueError("Use one nonnegative relative cost per component")
        self._binding = _key(
            ["origami.credit/1", self._names, self._features, _id(receiver), costs]
        )
        self._cost = np.array(
            [
                sum(costs[j] for j in range(len(costs)) if i & (1 << j))
                for i in range(1 << len(costs))
            ]
        )
        self._trees = None
        self._settings = None

    @property
    def components(self):
        return self._names

    @property
    def features(self):
        return self._features

    def subset(self, mask):
        if type(mask) is not int or not 0 <= mask < len(self._cost):
            raise ValueError("Invalid mask")
        return _subset(self._names, mask)

    def fit(self, x, y, *, groups, checks, seed=7901, structured=True):
        """Train a proposal only. checks is (traces, outcomes, groups) for development."""
        x = _features(x, len(self.features))
        z, t, other = checks
        z = _features(z, len(self.features))
        if (
            type(seed) is not int
            or not 0 <= seed < 2**32
            or type(structured) is not bool
        ):
            raise ValueError("Invalid seed or scoring mode")
        y = _labels(y, len(x), len(self._cost))
        t = _labels(t, len(z), len(self._cost))
        if (
            len(x) < 16
            or len(groups) != len(x)
            or len(other) != len(z)
            or {_id(s) for s in groups} & {_id(s) for s in other}
        ):
            raise ValueError(
                "Need at least 16 training rows and disjoint development groups"
            )
        trees = _trees_fit(
            x, np.column_stack([y, _minimal(y) if structured else y]), seed
        )
        result = _tune(
            _run(trees, z),
            t,
            self._cost,
            (0.0, 0.15, 0.5, 1.0) if structured else (0.0,),
        )
        self._trees = trees
        self._settings = result["bonus"], result["margin"]
        return dict(result, training=len(x), development=len(t))

    def predict(self, traces, *, singles=False):
        """Return proposed masks before any external success signal. Zero preserves."""
        if not self._trees:
            raise RuntimeError("Fit or load the policy")
        x = _features(traces, len(self.features))
        raw = _run(self._trees, x)
        cost = self._cost.copy()
        if singles:
            cost[[i.bit_count() > 1 for i in range(len(cost))]] = np.inf
        return _choose(raw, cost, *self._settings)

    def audit(self, traces, outcomes):
        """Paired holdout counts. Reject any regression or lack of improvement."""
        pred = self.predict(traces)
        y = _labels(outcomes, len(pred), len(self._cost))
        s = _audit(y, pred)
        return dict(s, accepted=s["lost"] == 0 and s["gained"] > 0)

    def repair(self, trace, *, attempt, verify):
        """Try at most one change after a verified failure. Callbacks must isolate effects.

        Verify returns True, False or None. Unknown baseline or failed candidate
        returns no answer. Only the caller owns persistence and authorization.
        """
        if not callable(attempt) or not callable(verify):
            raise ValueError("Need isolated trials and a verifier")
        mask = int(self.predict([trace])[0])
        baseline = attempt(())
        verdict = verify(baseline)
        if verdict is True:
            return dict(action="preserve", change=(), value=baseline)
        if verdict is not False or not mask:
            return dict(action="investigate", change=(), value=None)
        selected = self.subset(mask)
        candidate = attempt(selected)
        if verify(candidate) is True:
            return dict(action="repair", change=selected, value=candidate)
        return dict(action="investigate", change=selected, value=None)

    def save(self, path):
        """Write immutable numeric JSON. The caller keeps the trusted digest."""
        if not self._trees:
            raise RuntimeError("Fit or load the policy")
        body = dict(
            binding=self._binding,
            settings=self._settings,
            trees=[[v.tolist() for v in tree] for tree in self._trees],
        )
        data = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > 24 * 1024**2:
            raise ValueError("Policy too large")
        write_once(Path(path), data)
        return hashlib.sha256(data).hexdigest()

    def load(self, path, *, sha256):
        with Path(path).open("rb") as f:
            data = f.read(24 * 1024**2 + 1)
        if len(data) > 24 * 1024**2 or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("Wrong digest or size")
        d = json.loads(data)
        if d.get("binding") != self._binding or len(d["trees"]) != 24:
            raise ValueError("Wrong receiver, schema or policy")
        a, b = d["settings"]
        if a not in (0.0, 0.15, 0.5, 1.0) or b not in (
            0.0,
            0.03,
            0.1,
            0.2,
            0.4,
            0.6,
            1.0,
            2.0,
        ):
            raise ValueError("Invalid settings")
        trees = []
        for vals in d["trees"]:
            l, r, i, h, v = map(np.asarray, vals)
            n = len(l)
            if (
                not 1 <= n <= 511
                or any(u.shape != (n,) for u in (l, r, i, h))
                or v.shape != (n, 2 * len(self._cost))
                or any(u.dtype.kind != "i" for u in (l, r, i))
                or not np.isfinite(h).all()
                or not np.isfinite(v).all()
                or (v < 0).any()
                or (v > 1).any()
            ):
                raise ValueError("Bad node table")
            branch = l != -1
            if (
                not np.array_equal(branch, r != -1)
                or any(
                    ((u[branch] <= np.flatnonzero(branch)) | (u[branch] >= n)).any()
                    for u in (l, r)
                )
                or ((i[branch] < 0) | (i[branch] >= len(self.features))).any()
            ):
                raise ValueError("Bad split")
            depth = np.zeros(n, int)
            for j in np.flatnonzero(branch):
                depth[[l[j], r[j]]] = depth[j] + 1
            if depth.max() > 8:
                raise ValueError("Bad depth")
            trees.append((l, r, i, h, v))
        self._trees, self._settings = trees, (a, b)
