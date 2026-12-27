"""Bounded verification of predicted differences using an independent observer."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from copy import deepcopy
import hashlib, json
import numpy as np
from .engine import Evolve, EvolveConfig
from .consequence_reader import readings, features


def _text(value):
    if (
        type(value) is not str
        or not value.strip()
        or len(value) > 1024
        or not value.isprintable()
        or value != value.strip()
    ):
        raise ValueError("Use short printable text without surrounding whitespace")
    return value


@dataclass(frozen=True)
class Consequence:
    """A key and two alternative outcomes. True denotes the first outcome."""

    key: str
    first: str
    second: str
    context: str = ""
    cost: int = 1

    def __post_init__(self):
        for value in (self.key, self.first, self.second):
            _text(value)
        if self.context != "":
            _text(self.context)
        if (
            self.first.casefold() == self.second.casefold()
            or type(self.cost) is not int
            or not 1 <= self.cost <= 100
        ):
            raise ValueError("Use different outcomes and an integer cost in 1..100")

    def row(self, statement):
        return (
            _text(statement) + (" " + self.context if self.context else ""),
            self.first,
            self.second,
        )


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def _fit(z, y):
    # Regularized logistic readout. Symmetry under alternative exchange fixes the intercept.
    scale = np.sqrt(np.mean(z * z, axis=0)).clip(min=1e-6)
    x = z / scale
    w = np.zeros(x.shape[1])
    eye = np.eye(len(w)) * 4
    for _ in range(24):
        p = _sigmoid(x @ w)
        step = np.linalg.solve(
            x.T @ ((p * (1 - p))[:, None] * x) + eye, x.T @ (p - y) + eye @ w
        )
        w -= step
        if np.max(abs(step)) < 1e-9:
            break
    return w / scale


def _banks(z, y):
    return np.column_stack(
        [_fit(z, y)]
        + [np.eye(z.shape[1])[:, i] * _fit(z[:, [i]], y)[0] for i in range(z.shape[1])]
    )


_DEFAULT = np.column_stack(([0.6, 1, 0.5, 1], np.diag([1, 2, 1, 3])))
_PRIOR = np.array([0.4, 0.15, 0.15, 0.25, 0.05])
_POLICIES = (
    "adaptive",
    "static",
    "forward",
    "inverse",
    "order",
    "surface",
    "independent",
    "uncertainty",
    "confidence",
    "contrast",
    "raw_order",
    "single",
    "sum",
    "pooled",
)


def _validate(observe, budget, policy):
    if (
        type(policy) is not str
        or policy not in _POLICIES
        or type(budget) is not int
        or not 0 <= budget <= 1200
        or not callable(observe)
    ):
        raise ValueError("Invalid policy, budget or observer")


def _search(panel, observe, budget, policy):
    _validate(observe, budget, policy)
    bank = np.array(panel["bank"])
    weights = _PRIOR.copy()
    left, right = panel["statements"]
    remaining = budget
    log = []
    options = {}
    for item in panel["options"]:
        q = Consequence(**item["probe"])
        z = np.array(item["features"])
        v = z @ bank
        p = _sigmoid(v)
        d = abs(v[0] - v[1])
        a, b = p[:, 0]
        raw = item["raw"]
        scores = dict(
            forward=abs(z[0, 1] - z[1, 1]),
            inverse=abs(z[0, 2] - z[1, 2]),
            order=abs(z[0, 0] - z[1, 0]),
            surface=abs(z[0, 3] - z[1, 3]),
            independent=a * (1 - b) + b * (1 - a),
            uncertainty=a * (1 - a) + b * (1 - b),
            confidence=abs(a - 0.5) + abs(b - 0.5),
            contrast=d[0],
            raw_order=abs(raw[0][0] - raw[1][0]),
            single=abs(a - 0.5),
            sum=abs(sum(raw[0][2]) - sum(raw[0][3]) - sum(raw[1][2]) + sum(raw[1][3])),
            pooled=abs(a - b),
        )
        options[q.key] = (q, p, d, scores)
    while options:
        ranking = []
        for key, (q, p, d, scores) in options.items():
            if q.cost > remaining:
                continue
            gain = (
                float(weights @ np.tanh(d / 4))
                if policy in ("adaptive", "static")
                else float(scores[policy])
            )
            ranking.append((gain / q.cost, key))
        if not ranking:
            break
        ranking.sort(key=lambda t: (-t[0], t[1]))
        utility, key = ranking[0]
        q, p, d, scores = options.pop(key)
        pred = p @ weights if policy in ("adaptive", "static") else p[:, 0]
        remaining -= q.cost
        step = dict(
            key=key,
            cost=q.cost,
            utility=utility,
            ranking=ranking,
            weights=weights.tolist(),
            probability=pred.tolist(),
            prediction=[bool(t > 0.5) if t != 0.5 else None for t in pred],
        )
        result = observe(left, right, q)
        if (
            type(result) not in (tuple, list)
            or len(result) != 2
            or not all(t is None or type(t) is bool for t in result)
        ):
            raise ValueError("Observer must return two booleans or unknowns (None)")
        step["observed"] = list(result)
        log.append(step)
        if None not in result and result[0] != result[1]:
            if left == right:
                raise ValueError("Contradiction on identical inputs")
            break
        if policy == "adaptive":
            for probabilities, truth in zip(p, result):
                if truth is not None:
                    weights *= probabilities if truth else 1 - probabilities
                    weights /= weights.sum()
    witness = None
    if log and None not in log[-1]["observed"] and len(set(log[-1]["observed"])) == 2:
        witness = log[-1]["key"]
    return dict(
        status="distinguished" if witness is not None else "unresolved",
        witness=witness,
        spent=budget - remaining,
        budget=budget,
        policy=policy,
        steps=log,
    )


class ConsequenceVerifier:
    """Search for an observed difference between two statements with frozen Evolve."""

    def __init__(
        self,
        model,
        *,
        backend="auto",
        device="auto",
        max_weight_gb=4,
        labels=("A", "B"),
    ):
        if (
            type(labels) not in (tuple, list)
            or len(labels) != 2
            or any(not _text(x).isalpha() for x in labels)
        ):
            raise ValueError("Use two single-token answer labels")
        self._engine = n = Evolve(
            model,
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
            config=EvolveConfig(depth=2, rank=8, tokens=2, candidates=0),
        )
        try:
            self._labels = tuple(labels)
            codes = [n.tok.encode(" " + s, add_special_tokens=False) for s in labels]
            if (
                any(
                    len(x) != 1
                    or x[0]
                    in (getattr(n.tok, "unk_token_id", None), n.tok.eos_token_id)
                    for x in codes
                )
                or codes[0] == codes[1]
            ):
                raise ValueError("Need distinct single-token answer labels")
            self._ids = [x[0] for x in codes]
            self._bank = _DEFAULT.copy()
            self._binding = dict(
                schema="origami.consequence/1",
                model=n.profile,
                backend=n.backend,
                labels=list(labels),
                calibration=None,
            )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._engine is not None:
            self._engine.close()
        self._engine = None

    def _read(self, rows):
        if self._engine is None:
            raise RuntimeError("Closed verifier")
        raw, work = readings(self._engine, rows, self._labels, self._ids)
        return raw, [features(x, y) for x, y in zip(raw, rows)], work

    def calibrate(self, examples):
        """Fit a small readout on (premise, probe, verified first-is-correct) triples."""
        if type(examples) not in (tuple, list) or not 8 <= len(examples) <= 1024:
            raise ValueError("Supply 8..1024 verified examples")
        rows = []
        y = []
        for premise, q, target in examples:
            if type(q) is not Consequence or type(target) is not bool:
                raise ValueError("Invalid labeled example")
            rows.append(q.row(premise))
            y.append(target)
        if len({(p, *sorted((a, b))) for p, a, b in rows}) != len(rows):
            raise ValueError("Repeated calibration item")
        raw, z, work = self._read(rows)
        bank = _banks(np.array(z), np.array(y, dtype=float))
        self._binding["calibration"] = _digest([rows, y])
        self._bank = bank
        return dict(
            digest=self._binding["calibration"],
            bank=bank.tolist(),
            work=work,
            raw=raw,
            features=z,
        )

    def measure(self, left, right, probes):
        """Measure every alternative before any external feedback."""
        if (
            type(probes) not in (tuple, list)
            or not 1 <= len(probes) <= 12
            or any(type(q) is not Consequence for q in probes)
        ):
            raise ValueError("Supply 1..12 consequence probes")
        if len(set(q.key for q in probes)) != len(probes) or len(
            {(q.context, *sorted([q.first, q.second])) for q in probes}
        ) != len(probes):
            raise ValueError("Duplicate question or key")
        raw, z, work = self._read([q.row(s) for q in probes for s in (left, right)])
        options = [
            dict(
                probe=asdict(q),
                raw=raw[2 * i : 2 * i + 2],
                features=z[2 * i : 2 * i + 2],
            )
            for i, q in enumerate(probes)
        ]
        return dict(
            **deepcopy(self._binding),
            statements=[left, right],
            bank=self._bank.tolist(),
            work=work,
            options=options,
        )

    def preview(self, left, right, probes, *, budget=2, policy="adaptive"):
        """Inspect the next affordable test before spending review credit. No observer call."""
        _validate(bool, budget, policy)
        panel = self.measure(left, right, probes)
        proposed = _search(panel, lambda *_: (None, None), budget, policy)["steps"]
        if not proposed:
            return dict(panel=panel, proposal=None)
        step = proposed[0]
        step.pop("observed")
        a, b = step["probability"]
        step["if_different"] = [a > b, b > a] if a != b else None
        return dict(panel=panel, proposal=step)

    def verify(self, left, right, probes, observe, *, budget=2, policy="adaptive"):
        """Request independent observations until a witness is found or credit runs out."""
        _validate(observe, budget, policy)
        panel = self.measure(left, right, probes)
        result = _search(panel, observe, budget, policy)
        return dict(**result, panel=panel, digest=_digest([panel, result]))

    def replay(self, record, observe):
        """Remeasure on this session and recheck the selected observations exactly."""
        record = deepcopy(record)
        if type(record) is not dict or type(record.get("panel")) is not dict:
            raise ValueError("Expected a local verification record")
        panel = record["panel"]
        result = {k: v for k, v in record.items() if k not in ("panel", "digest")}
        if _digest([panel, result]) != record.get("digest"):
            raise ValueError("Damaged record")
        budget, policy = result["budget"], result["policy"]
        _validate(observe, budget, policy)
        if len(panel["statements"]) != 2 or not 1 <= len(panel["options"]) <= 12:
            raise ValueError("Invalid measurement dimensions")
        axes = [Consequence(**row["probe"]) for row in panel["options"]]
        check = self.measure(*panel["statements"], axes)
        if _digest(check) != _digest(panel):
            raise ValueError(
                "Model readings or calibration changed before observer replay"
            )
        if result.get("mode") == "ordered":
            rechecked = _discover(
                check,
                observe,
                budget,
                result["low"],
                result["high"],
                policy,
                result.get("boundaries"),
            )
        else:
            rechecked = _search(check, observe, budget, policy)
        if _digest(rechecked) != _digest(result):
            raise ValueError("Verification differs from recorded run")
        return True

    @staticmethod
    def capture_boundaries(reference, axes, read, *, budget, low=0, high=31):
        """Measure a prior monotone service. Read(reference, axis, point) returns a bool.
        Require enough credit up front for the worst case, including endpoint checks.
        """
        _text(reference)
        _bounds(low, high, budget)
        if (
            not callable(read)
            or type(axes) not in (tuple, list)
            or not 1 <= len(axes) <= 12
            or any(type(q) is not Consequence or q.cost != 1 for q in axes)
        ):
            raise ValueError("Supply 1..12 unit-cost axes and a trusted reader")
        axes = tuple(axes)
        if len({q.key for q in axes}) != len(axes) or len(
            {(q.context, *sorted((q.first, q.second))) for q in axes}
        ) != len(axes):
            raise ValueError("Repeated axis")
        if budget < len(axes) * ((high - low - 1).bit_length() + 1):
            raise ValueError(
                "Insufficient setup budget for worst-case search and edge checks"
            )
        history = []
        limits = {}
        for q in axes:
            seen = {}

            def sample(x):
                if x not in seen:
                    if len(history) >= budget:
                        raise RuntimeError("Setup budget exhausted")
                    outcome = read(reference, q, x)
                    if type(outcome) is not bool:
                        raise ValueError("Setup requires verified boolean outcomes")
                    history.append([q.key, x, outcome])
                    seen[x] = outcome
                return seen[x]

            lo, hi = low, high
            while hi - lo > 1:
                point = (lo + hi) // 2
                if sample(point):
                    hi = point
                else:
                    lo = point
            if sample(lo) or not sample(hi):
                raise ValueError("No confirmed adjacent fail/pass boundary")
            limits[q.key] = hi
        body = dict(
            reference=reference,
            axes=[asdict(q) for q in axes],
            limits=limits,
            history=history,
            spent=len(history),
            budget=budget,
            low=low,
            high=high,
        )
        return dict(**body, digest=_digest(body))

    def discover(
        self,
        left,
        right,
        axes,
        observe,
        *,
        budget=10,
        low=0,
        high=31,
        policy="adaptive",
        boundaries=None,
    ):
        """Construct integer tests on ordered axes. Assume both fail at low and pass at high.
        Observer takes (left, right, axis, point) and returns two pass flags.
        """
        _bounds(low, high, budget)
        _validate(observe, budget, policy)
        panel = self.measure(left, right, axes)
        result = _discover(panel, observe, budget, low, high, policy, boundaries)
        return dict(**result, panel=panel, digest=_digest([panel, result]))


def _bounds(low, high, budget):
    if (
        any(type(v) is not int for v in (low, high, budget))
        or not 1 < high - low <= 2**30
        or not 0 <= budget <= 1200
    ):
        raise ValueError(
            "Use a bounded integer interval with an interior and budget 0..1200"
        )


def _discover(panel, observe, budget, low, high, policy, boundaries=None):
    _bounds(low, high, budget)
    qs = {q.key: q for q in (Consequence(**r["probe"]) for r in panel["options"])}
    if any(q.cost != 1 for q in qs.values()):
        raise ValueError("Ordered probes require unit costs")
    rank = _search(panel, lambda *args: (None, None), 1, policy)["steps"][0]["ranking"]
    if boundaries is not None:
        # Reconstruct the snapshot solely from its original observations. Fail
        # before consulting the current observer on malformed or unrelated records.
        saved = deepcopy(boundaries)
        if (
            type(saved) is not dict
            or type(saved.get("history")) is not list
            or len(saved["history"]) > 1200
        ):
            raise ValueError("Invalid snapshot")
        past = iter(saved["history"])

        def historical(reference, q, x):
            entry = next(past, None)
            if type(entry) is not list or len(entry) != 3 or entry[:2] != [q.key, x]:
                raise ValueError("Snapshot observation mismatch")
            return entry[2]

        snap = ConsequenceVerifier.capture_boundaries(
            panel["statements"][0],
            list(qs.values()),
            historical,
            budget=saved.get("budget"),
            low=low,
            high=high,
        )
        if _digest(snap) != _digest(saved):
            raise ValueError(
                "Snapshot does not match this reference, scope or axis order"
            )
        return _refine(
            panel["statements"],
            [qs[key] for _, key in rank],
            observe,
            budget,
            low,
            high,
            policy,
            snap,
        )
    return _refine(
        panel["statements"],
        [qs[key] for _, key in rank],
        observe,
        budget,
        low,
        high,
        policy,
    )


def _refine(statements, axes, observe, budget, low, high, policy, boundaries=None):
    trace = []
    witness = None
    for q in axes:
        lo, hi = low, high
        if boundaries is not None:
            first = boundaries["limits"][q.key]
            lo, hi = first - 1, first
            pending = [lo, hi]
        while len(trace) < budget and (hi - lo > 1 if boundaries is None else pending):
            x = (lo + hi) // 2 if boundaries is None else pending.pop()
            answer = observe(*statements, q, x)
            if (
                type(answer) not in (list, tuple)
                or len(answer) != 2
                or not all(a is None or type(a) is bool for a in answer)
            ):
                raise ValueError("Observer must return two booleans or unknowns (None)")
            trace.append(
                dict(axis=q.key, interval=[lo, hi], point=x, observed=list(answer))
            )
            if (
                boundaries is not None
                and answer[0] is not None
                and answer[0] != (x == hi)
            ):
                raise ValueError("Stale baseline at a checked boundary")
            if None in answer:
                break
            if answer[0] != answer[1]:
                if statements[0] == statements[1]:
                    raise ValueError("Contradiction on identical inputs")
                witness = [q.key, x]
                break
            if boundaries is not None:
                continue
            if answer[0]:
                hi = x
            else:
                lo = x
        if witness or len(trace) >= budget:
            break
    return dict(
        **({} if boundaries is None else {"boundaries": boundaries}),
        mode="ordered",
        status="distinguished" if witness else "unresolved",
        witness=witness,
        steps=trace,
        order=[q.key for q in axes],
        policy=policy,
        spent=len(trace),
        budget=budget,
        low=low,
        high=high,
    )
