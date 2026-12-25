"""Cost-bounded selection of a local, paired classification receiver."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from types import MappingProxyType
import hashlib
import numpy as np
from .discovery import _name, _seal
from .mastery import _inverse

_METHODS = ("raw", "pool", "forward", "backward", "center", "ridge", "residual")
_POLICIES = (
    "adaptive",
    "conventional",
    "interaction",
    "ungated",
    "no_residual",
    "shifted",
    "frozen",
    "plain",
    "preserve",
    "pool",
)


def _array(x):
    z = np.asarray(x)
    if (
        z.dtype.kind not in "fiu"
        or not np.isfinite(z).all()
        or np.any(z > 1e9)
        or np.any(z < -1e9)
    ):
        raise ValueError("Expected finite numerical measurements within ±1e9")
    return z.astype(np.float64)


def _freeze(x):
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


def _hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class ReceiverFrame:
    """All calibration and development rows at one checkpoint, in that order."""

    checkpoint: str
    keys: tuple
    targets: np.ndarray
    scores: np.ndarray
    protected: dict = field(default_factory=dict)
    updates: int = 0
    parent: str | None = None

    def __post_init__(self):
        if (
            not _name(self.checkpoint)
            or type(self.updates) != int
            or not 0 <= self.updates <= 65536
            or (self.updates == 0 and self.parent is not None)
            or (self.updates and not _name(self.parent))
        ):
            raise ValueError(
                "Supply a frozen reference or a linked, cumulative update count"
            )
        if (
            not isinstance(self.keys, (list, tuple))
            or not 4 <= len(self.keys) <= 4096
            or not all(map(_name, self.keys))
            or len(set(self.keys)) != len(self.keys)
        ):
            raise ValueError("Use distinct calibration and development IDs")
        if (
            not isinstance(self.protected, (dict, MappingProxyType))
            or len(self.protected) > 4096
            or any(not _name(k) or type(v) != bool for k, v in self.protected.items())
            or set(self.keys).intersection(self.protected)
        ):
            raise ValueError(
                "Separate named protected outcomes from the fitting panels"
            )
        z = _array(self.scores)
        y = np.asarray(self.targets)
        n = len(self.keys)
        if (
            z.ndim != 4
            or z.shape[0] != n
            or not 1 <= z.shape[1] <= 8
            or z.shape[2] != 2
            or not 2 <= z.shape[3] <= 64
            or y.shape != (n,)
            or y.dtype.kind not in "iu"
            or np.any(y < 0)
            or np.any(y >= z.shape[-1])
        ):
            raise ValueError(
                "Use logits [source, form, 2, class] and forward labels [source]"
            )
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "targets", _freeze(y.astype(np.int64)))
        object.__setattr__(self, "scores", _freeze(z))
        object.__setattr__(self, "protected", MappingProxyType(dict(self.protected)))

    def fingerprint(self):
        return _seal(
            [
                self.checkpoint,
                self.parent,
                self.keys,
                self.scores.shape,
                _hash(self.scores),
                _hash(self.targets),
                self.updates,
                dict(self.protected),
            ]
        )


def _softmax(x):
    v = np.exp(x - x.max(1, keepdims=True))
    return v / v.sum(1, keepdims=True)


def _aligned(z, inv):
    a = z[:, 0]
    b = z[:, 1, inv]
    return a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)


def _features(z, inv, method):
    a, b = _aligned(z, inv)
    if method == "ridge":
        return np.concatenate([a, b], axis=1), 0.0
    if method == "product":
        x, y = _softmax(a), _softmax(b)
        return np.concatenate([x, y, x * y], axis=1), 0.0
    # Preserve the aligned mean. Learn only a correction from directional
    # disagreement, its interaction with the shared response and its energy.
    p = _softmax((a + b) / 2)
    d = (_softmax(a) - _softmax(b)) / 2
    return np.concatenate([d, d * p, d * d], axis=1), p


def _fit(method, z, y, inv):
    if method == "center":
        return dict(bias=z.mean(0).tolist())
    if method not in ("ridge", "residual", "product"):
        return {}
    x, prior = _features(z, inv, method)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 0.01)
    x = (x - mu) / sd
    target = np.eye(len(inv))[y] - prior
    bias = target.mean(0) if method != "residual" else np.zeros(len(inv))
    lam = 0.25 * len(y)
    weight = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ (target - bias))
    return dict(
        mu=mu.tolist(), sd=sd.tolist(), weight=weight.tolist(), bias=bias.tolist()
    )


def _apply(method, z, inv, w):
    if method == "raw":
        return z
    if method == "center":
        return z - np.array(w["bias"])
    a, b = _aligned(z, inv)
    if method == "pool":
        f = (a + b) / 2
    elif method in ("forward", "backward"):
        f = a if method == "forward" else b
    elif method in ("ridge", "residual", "product"):
        x, prior = _features(z, inv, method)
        scaled = (x - np.asarray(w["mu"])) / np.asarray(w["sd"])
        f = (
            prior
            + np.clip(scaled, -6, 6) @ np.asarray(w["weight"])
            + np.asarray(w["bias"])
        )
    else:
        raise ValueError("Unknown receiver method")
    return np.stack([f, f[:, inv]], axis=1)


def _pred(z):
    if not np.isfinite(z).all():
        raise ArithmeticError("Invalid receiver result")
    return np.where((z == z.max(2, keepdims=True)).sum(2) == 1, z.argmax(2), -1)


def _leader(rows):
    # Ordered by update count, template and method beforehand. Prefer early on exact ties.
    return max(rows, key=lambda r: (r["items"], r["pairs"]))


def _gain(new, old, minimum):
    delta = new["credit"] - old["credit"]
    gain = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    return dict(gain=gain, se=se, accept=gain >= minimum and gain > se)


def _evaluate(frame, n, inv, method_list, shift, lost):
    truth = np.stack([frame.targets[n:], inv[frame.targets[n:]]], 1)
    out = []
    for j in range(frame.scores.shape[1]):
        z = frame.scores[:, j]
        for method in method_list:
            train = z[:n]
            if shift and method == "residual":
                train = train.copy()
                train[:, 1] = np.roll(train[:, 1], 1, axis=0)
            weights = _fit(method, train, frame.targets[:n], inv)
            pred = _pred(_apply(method, z[n:], inv, weights))
            good = pred == truth
            raw = frame.updates == 0 and j == 0 and method == "raw"
            out.append(
                dict(
                    checkpoint=frame.checkpoint,
                    updates=frame.updates,
                    form=j,
                    method=method,
                    action=(
                        "train" if frame.updates else "preserve" if raw else "calibrate"
                    ),
                    lost=lost,
                    items=int(good.sum()),
                    pairs=int(good.all(1).sum()),
                    credit=good.mean(1),
                    weights=weights,
                )
            )
    return out


def _public(row):
    return {k: v for k, v in row.items() if k not in ("credit", "weights")}


@dataclass(frozen=True)
class ReceiverPolicy:
    """Screen a frozen model before optionally requesting a bounded training trajectory."""

    max_updates: int = 256
    min_gain: float = 0.02
    sufficient: float | None = 0.90
    rule: str = "adaptive"

    def __post_init__(self):
        if (
            type(self.max_updates) != int
            or not 0 <= self.max_updates <= 65536
            or type(self.min_gain) not in (int, float)
            or not 0 <= self.min_gain <= 1
            or (
                self.sufficient is not None
                and (
                    type(self.sufficient) not in (float, int)
                    or not 0 <= self.sufficient <= 1
                )
            )
            or self.rule not in _POLICIES
        ):
            raise ValueError(
                "Check receiver rule, update limit and fractional thresholds"
            )

    def run(self, reference, *, calibration_size, inverse, trials=()):
        """trials must yield a single linked trajectory within the declared cap.

        The default stops before opening the iterator on a sufficient frozen score.
        The caller owns optimization, actual work limits, independent data and restoration.
        """
        if not isinstance(reference, ReceiverFrame) or reference.updates:
            raise ValueError("Start with an untrained reference")
        n = calibration_size
        if type(n) != int or not 2 <= n <= len(reference.keys) - 2:
            raise ValueError(
                "Split off at least two development and two calibration rows"
            )
        inv = _inverse(inverse, reference.scores.shape[-1])
        if reference.protected and not any(reference.protected.values()):
            raise ValueError("No protected successes")
        methods = (
            _METHODS[:-1] if self.rule in ("conventional", "no_residual") else _METHODS
        )

        if self.rule == "interaction":
            methods = (*_METHODS[:-1], "product")

        def inspect(f):
            lost = sum(v and not f.protected[k] for k, v in reference.protected.items())
            return _evaluate(f, n, inv, methods, self.rule == "shifted", lost)

        rows = inspect(reference)
        raw = rows[0]
        best = _leader(rows)
        first = _gain(best, raw, self.min_gain)
        gated = self.rule in ("adaptive", "no_residual", "shifted", "frozen")
        if self.rule in ("preserve", "plain"):
            best = raw
        elif self.rule == "pool":
            best = rows[1]
        elif gated and not first["accept"]:
            best = raw
        cold = best
        enough = (
            self.sufficient is not None and best["credit"].mean() >= self.sufficient
        )
        skip = (
            self.rule in ("frozen", "preserve", "pool")
            or not self.max_updates
            or enough
        )
        checks = [reference.fingerprint()]
        last = reference
        seen = {last.checkpoint}
        if not skip:
            source = iter(trials)
            try:
                for f in source:
                    if (
                        not isinstance(f, ReceiverFrame)
                        or len(checks) > 16
                        or f.keys != reference.keys
                        or f.scores.shape != reference.scores.shape
                        or not np.array_equal(f.targets, reference.targets)
                        or f.parent != last.checkpoint
                        or f.checkpoint in seen
                        or not last.updates < f.updates <= self.max_updates
                        or f.protected.keys() != reference.protected.keys()
                    ):
                        raise ValueError(
                            "Changed panel, invalid chain or exceeded receiver budget"
                        )
                    rows.extend(inspect(f))
                    last = f
                    checks.append(f.fingerprint())
                    seen.add(f.checkpoint)
                    if last.updates == self.max_updates or len(checks) == 17:
                        break
            finally:
                close = getattr(source, "close", None)
                if close:
                    close()
        eligible = [r for r in rows if r["updates"] and not r["lost"]]
        if self.rule == "plain":
            eligible = [r for r in eligible if r["method"] == "raw" and r["form"] == 0]
        training = None
        if eligible:
            challenger = _leader(eligible)
            training = _gain(challenger, best, self.min_gain)
            if gated:
                if training["accept"]:
                    best = challenger
            elif self.rule == "plain":
                if challenger["items"] > best["items"]:
                    best = challenger
            else:
                best = _leader([best, challenger])
        diagnostics = []
        for j in range(reference.scores.shape[1]):
            z = reference.scores[n:, j]
            p = _pred(z)
            pool = _pred(_apply("pool", z, inv, {}))
            truth = reference.targets[n:]
            diagnostics.append(
                dict(
                    constant=bool(p.min() >= 0 and p.max() == p.min()),
                    ties=int((p < 0).sum()),
                    paired_recoveries=int(
                        ((pool[:, 0] == truth) & (p[:, 0] != truth)).sum()
                    ),
                    paired_losses=int(
                        ((pool[:, 0] != truth) & (p[:, 0] == truth)).sum()
                    ),
                )
            )
        report = dict(
            schema="origami.receiver/1",
            policy=asdict(self),
            calibration=n,
            development=len(reference.keys) - n,
            inverse=inv.tolist(),
            frames=checks,
            updates_spent=last.updates,
            training_skipped=last is reference,
            sufficient=bool(enough),
            protected_successes=sum(reference.protected.values()),
            baseline=_public(raw),
            frozen=_public(cold),
            choice=_public(best),
            weights=best["weights"],
            calibration_gate=first,
            training_gate=training,
            diagnostics=diagnostics,
            results=list(map(_public, rows)),
        )
        return dict(**report, digest=_seal(report))

    @staticmethod
    def predict(report, scores, *, checkpoint, form):
        """Predict one pair per source from the chosen template. Ties return -1."""
        if (
            not isinstance(report, dict)
            or report.get("schema") != "origami.receiver/1"
            or _seal({k: v for k, v in report.items() if k != "digest"})
            != report.get("digest")
        ):
            raise ValueError("Changed receiver report")
        choice = report["choice"]
        if (
            choice["checkpoint"] != checkpoint
            or type(form) != int
            or choice["form"] != form
        ):
            raise ValueError("Wrong model checkpoint or form")
        z = _array(scores)
        if (
            z.ndim != 3
            or not 1 <= len(z) <= 65536
            or z.shape[1:] != (2, len(report["inverse"]))
        ):
            raise ValueError("Use [source,2,class] scores from the chosen template")
        inv = _inverse(report["inverse"], z.shape[-1])
        return _pred(_apply(choice["method"], z, inv, report["weights"]))

    def verify(self, report, reference, *, trials=()):
        """Replay a receipt using previously recorded evidence only."""
        fresh = self.run(
            reference,
            calibration_size=report["calibration"],
            inverse=report["inverse"],
            trials=trials,
        )
        if _seal(fresh) != _seal(report):
            raise ValueError("Receiver decision did not reproduce")
        return True
