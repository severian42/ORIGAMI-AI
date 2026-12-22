"""Sequential, receiver-specific updates to a frozen decoder's final MLP."""

from dataclasses import dataclass
from time import perf_counter
import numpy as np

MODES = (
    "sequential",
    "replay",
    "distill",
    "contrast",
    "uniform_bias",
    "project",
    "no_geometry",
    "shuffled",
    "adaptive",
)
STEPS = (0.25, 0.5, 1.0)


def cat(rows):
    return np.concatenate(rows, axis=0)


@dataclass(frozen=True)
class Frame:
    # q is the pre-normalization A-B numerator divided by the original RMS.
    x: np.ndarray
    q: np.ndarray
    inv: float
    y: np.ndarray
    width: int
    profile: str

    @classmethod
    def from_hidden(cls, x, h, y, head, scale, eps, profile):
        if (
            x.ndim != 3
            or x.shape[:2] != h.shape[:2]
            or h.ndim != 3
            or h.shape[1] != 2
            or len(h) == 0
        ):
            raise ValueError("Use nonempty paired MLP activations and residuals")
        y = np.asarray(y)
        if y.shape != (len(h),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Require one binary target per pair")
        w = receiver(head, scale)
        if (
            w.shape != (h.shape[2],)
            or not 0 < eps < 1
            or not np.isfinite(x).all()
            or not np.isfinite(h).all()
        ):
            raise ValueError("Invalid RMS receiver or activations")
        rms = np.sqrt(np.mean(h.astype(float) ** 2, axis=-1) + eps)
        # A hidden step t*w/||w||^2 changes the numerator by exactly t.
        # Save enough scalars to recompute the changed RMS without a linearization.
        return cls(
            x.astype(float) / rms[..., None],
            (h.astype(float) @ w) / rms,
            1 / (h.shape[-1] * (w @ w)),
            1.0 - 2 * y.astype(float),
            x.shape[-1],
            profile,
        )

    def score(self, a):
        diff = self.x @ a
        return (self.q + diff) / np.sqrt(1 + self.inv * diff * (2 * self.q + diff))

    def take(self, indices):
        return Frame(
            self.x[indices],
            self.q[indices],
            self.inv,
            self.y[indices],
            self.width,
            self.profile,
        )


def receiver(head, scale):
    head = np.asarray(head, float)
    scale = np.asarray(scale, float)
    if scale.ndim != 1 or head.shape != (2, len(scale)):
        raise ValueError("Two label rows and a matching RMS scale are required")
    w = (head[0] - head[1]) * scale
    if not np.isfinite(w).all() or np.linalg.norm(w) < 1e-7:
        raise ValueError("The selected receiver cannot separate these tokens")
    return w


def signed(scores, y):
    return scores * y[:, None] * np.array([1.0, -1.0])


def metrics(scores, y):
    v = signed(scores, y)
    ok = v > 0
    return dict(
        items=len(v),
        accuracy=float(ok.mean()),
        first=float(ok[:, 0].mean()),
        both=float(ok.all(1).mean()),
        aligned=float((v.mean(1) > 0).mean()),
        nll=float(np.logaddexp(0, -v).mean()),
        order_bias=float(abs(scores.mean(1)).mean()),
    )


def capability_map(frame, a):
    s = frame.score(a)
    result = metrics(s, frame.y)
    change = signed(s, frame.y).mean(1)
    # Two failures and order-sensitive successes can have identical accuracy.
    result.update(
        reversed=int((change < 0).sum()),
        masked=int(((change > 0) & (change <= np.abs(s.mean(1)))).sum()),
    )
    return result


def curriculum(score, y, relational):
    v = signed(score, y)
    difficulty = 1 / (1 + np.exp(np.clip(v, -40, 40)))
    # Smoothly emphasize costly, recoverable cases. Keep all examples in the fit.
    weight = 0.5 + difficulty.mean(1)
    if relational:
        weight += 0.5 * ((v.mean(1) > 0) & (v.min(1) <= 0))
    return weight / weight.mean()


def retention(old, new, y):
    a = signed(old, y) > 0
    b = signed(new, y) > 0
    return dict(
        lost=int((a & ~b).sum()),
        gained=int((b & ~a).sum()),
        drop=float(a.mean() - b.mean()),
        response_drift=float(np.abs(np.diff(new - old, axis=1) * 0.5).mean()),
    )


def regression(x, residual, weight, ratio, ridge):
    """A common two-row basis makes unit ratio exactly ordinary ridge regression."""
    f = cat([(x[:, 0] - x[:, 1]) * 0.5, x.mean(1)])
    b = cat([(residual[:, 0] - residual[:, 1]) * 0.5, residual.mean(1)])
    weights = np.sqrt(cat([weight, weight * ratio]))
    f = f * weights[:, None]
    gram = f @ f.T
    gram.flat[:: len(gram) + 1] += ridge
    step = f.T @ np.linalg.solve(gram, weights * b)
    if not np.isfinite(step).all():
        raise FloatingPointError("Non-finite optimizer proposal")
    return step


@dataclass(frozen=True)
class Settings:
    strategy: str = "distill"
    ridge: float = 0.1
    memory: int = 128
    max_drop: float = 0.03
    seed: int = 42
    rounds: int = 2

    def __post_init__(self):
        if self.strategy not in MODES:
            raise ValueError("Unknown training strategy")
        if any(
            type(v) not in (int, float) or not lo <= v <= hi
            for v, lo, hi in ((self.ridge, 1e-7, 100), (self.max_drop, 0, 1))
        ):
            raise ValueError("Invalid ridge or protection limit")
        if any(
            type(v) != int or not lo <= v <= hi
            for v, lo, hi in (
                (self.seed, 0, 2**32 - 1),
                (self.rounds, 1, 8),
                (self.memory, 1, 512),
            )
        ):
            raise ValueError("Invalid seed, round count or replay budget")


class Controller:
    """Only training rows and validation monitors enter this class."""

    def __init__(self, settings=Settings()):
        self.cfg = settings
        self.a = None
        self.bank = {}
        self.monitor = {}
        self._anchor = None
        self.best = {}
        self.history = []
        self.rng = np.random.default_rng(settings.seed)

    def protect(self, frame):
        """Register exact base-correct decisions before the first proposal."""
        if self.history or self._anchor is not None or not 1 <= len(frame.y) <= 256:
            raise ValueError("Protect up to 256 items once before training")
        base = frame.score(np.zeros(frame.width))
        n = int((signed(base, frame.y) > 0).sum())
        if not n:
            raise ValueError("No base-correct decision to protect")
        self._anchor = (frame, base)
        return n

    def _proposal(self, train, memory, risk):
        mode = self.cfg.strategy
        guided = mode in ("adaptive", "shuffled", "no_geometry", "uniform_bias")
        geometry = mode in ("adaptive", "shuffled", "contrast")
        pred = train.score(self.a)
        now = (
            curriculum(pred, train.y, geometry or mode == "uniform_bias")
            if guided
            else np.ones(len(pred))
        )
        target = train.y[:, None] * np.array([1.0, -1.0])
        x = train.x
        current = train.q + x @ self.a
        wt = now
        if memory:
            old_x = cat([row[0].x for row in memory])
            base = cat([row[0].q for row in memory])
            goal = cat([row[0].y for row in memory])[:, None] * np.array([1.0, -1.0])
            prior = cat([row[1] for row in memory])
            mix = 1 if mode == "replay" else 0.25
            target = cat([target, mix * goal + (1 - mix) * prior])
            current = cat([current, base + old_x @ self.a])
            wt = cat(
                [
                    wt,
                    np.full(
                        len(old_x),
                        (
                            0
                            if mode in ("sequential", "project")
                            else (1.0 + risk if guided else 1.0)
                        ),
                    ),
                ]
            )
            x = cat([x, old_x])
        if mode == "shuffled":
            # Keep every marginal (input, target) observation intact. Break only pairing.
            bounds = np.cumsum([0, len(pred)] + [len(row[0].x) for row in memory])
            order = cat(
                [
                    np.roll(np.arange(left, right), 1)
                    for left, right in zip(bounds, bounds[1:])
                ]
            )
            x = x.copy()
            current = current.copy()
            target = target.copy()
            for arr in (x, current, target):
                arr[:, 1] = arr[order, 1]
        ratio = 0.05 if geometry else 1.0
        if geometry and guided:
            # Increase the penalty for position bias when changing presentation masks a correct contrast.
            v = signed(pred, train.y)
            ratio += 0.25 * float(((v.mean(1) > 0) & (v.min(1) <= 0)).mean())
        step = regression(x, target - current, wt, ratio, self.cfg.ridge)
        if memory and mode == "project":
            basis, _ = np.linalg.qr(old_x.reshape(-1, train.width).T, mode="reduced")
            step -= basis @ (basis.T @ step)
        return step, dict(
            pair_rows=len(x),
            bias_weight=ratio,
            priority_range=[float(now.min()), float(now.max())],
            replay_pressure=risk,
        )

    def advance(self, name, train, gate):
        start = perf_counter()
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 80
            or name in self.bank
        ):
            raise ValueError("Give each skill a distinct name")
        if (
            len(self.bank) >= min(16, self.cfg.memory)
            or not 1 <= len(train.y) <= 512
            or not 1 <= len(gate.y) <= 256
        ):
            raise ValueError(
                "Limit skills to min(16, memory), training to 512 and monitoring to 256 per skill"
            )
        if (train.profile, train.width, train.inv) != (
            gate.profile,
            gate.width,
            gate.inv,
        ) or (self.monitor and self.profile != train.profile):
            raise ValueError("Incompatible training receiver")
        for frame in ([self._anchor[0]] if self._anchor else []) + list(
            self.monitor.values()
        ):
            if (train.profile, train.width, train.inv) != (
                frame.profile,
                frame.width,
                frame.inv,
            ):
                raise ValueError("Receiver mismatch")
        if self.a is None:
            self.a = np.zeros(train.width)
            self.profile = train.profile
        before = self.a.copy()
        gates = {**self.monitor, name: gate}

        def observe(a):
            return {k: f.score(a) for k, f in gates.items()}

        initial = observe(before)
        mapping = {k: capability_map(f, before) for k, f in gates.items()}
        initial_quality = metrics(initial[name], gate.y)
        chosen = (initial_quality["accuracy"], -initial_quality["nll"])
        selected = 0
        trials = []
        risk = 0.0
        memory = list(self.bank.values())
        try:
            for i in range(self.cfg.rounds):
                step, diag = self._proposal(train, memory, risk)
                origin = self.a.copy()
                maximum = 0.0
                for fraction in STEPS:
                    candidate = origin + fraction * step
                    pred = observe(candidate)
                    if not all(np.isfinite(v).all() for v in pred.values()):
                        raise FloatingPointError("Non-finite candidate")
                    preservation = {
                        k: retention(initial[k], pred[k], f.y)
                        for k, f in self.monitor.items()
                    }
                    report = {k: metrics(pred[k], f.y) for k, f in gates.items()}
                    drops = {
                        k: self.best[k] - report[k]["accuracy"] for k in self.monitor
                    }
                    worst = max(drops.values(), default=0.0)
                    maximum = max(maximum, worst)
                    ok = worst <= self.cfg.max_drop + 1e-10
                    protected = None
                    if self._anchor:
                        anchor, base = self._anchor
                        score = anchor.score(candidate)
                        if not np.isfinite(score).all():
                            raise FloatingPointError("Invalid protected score")
                        protected = retention(base, score, anchor.y)
                        ok = ok and protected["lost"] == 0
                    quality = (report[name]["accuracy"], -report[name]["nll"])
                    trials.append(
                        dict(
                            round=i + 1,
                            fraction=fraction,
                            feasible=ok,
                            peak_drop=drops,
                            retention=preservation,
                            metrics=report,
                            diagnostics=diag,
                            protected=protected,
                        )
                    )
                    if ok and quality > chosen:
                        chosen = quality
                        selected = len(trials)
                        self.a = candidate
                risk = min(8.0, max(0.0, maximum - self.cfg.max_drop) * 32)
            updated = observe(self.a)
            stats = {k: metrics(updated[k], f.y) for k, f in gates.items()}
            # A deterministic, balanced reservoir. Save teacher scores on admission.
            quota = self.cfg.memory // len(gates)
            bank = {
                k: (row.take(slice(0, quota)), z[:quota].copy())
                for k, (row, z) in self.bank.items()
            }
            ix = self.rng.permutation(len(train.y))[:quota]
            sample = train.take(ix)
            bank[name] = (sample, sample.q + sample.x @ self.a)
            record = dict(
                skill=name,
                capabilities=mapping,
                trials=trials,
                selected=selected,
                action="update" if selected else "preserve",
                metrics=stats,
                retention={
                    k: retention(initial[k], updated[k], f.y)
                    for k, f in self.monitor.items()
                },
                memory_items=sum(len(t.y) for t, _ in bank.values()),
                seconds=perf_counter() - start,
            )
        except BaseException:
            self.a = before if self.history else None
            raise
        self.bank = bank
        self.monitor = gates
        self.best = {
            k: max(v["accuracy"], self.best.get(k, 0)) for k, v in stats.items()
        }
        self.history.append(record)
        return record
