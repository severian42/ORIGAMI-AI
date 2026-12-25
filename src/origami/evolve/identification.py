"""Recover an executable endpoint predictor from a resettable experiment."""

from __future__ import annotations
from copy import deepcopy
from math import isfinite
from numbers import Real
from time import perf_counter
import numpy as np
from .discovery import _name, _seal
from .system_models import (
    _Stop,
    _finite,
    _grid,
    _equations,
    _execute,
    _predictions,
)


def _symbols(symbols):
    if (
        not isinstance(symbols, (tuple, list))
        or not 2 <= len(symbols) <= 6
        or not all(map(_name, symbols))
        or len(set(symbols)) != len(symbols)
    ):
        raise ValueError("Use 2–6 distinct command names")
    return tuple(symbols)


def _sequence(symbols, w):
    if (
        not isinstance(w, (tuple, list))
        or len(w) > 256
        or not all(_name(a) and a in symbols for a in w)
    ):
        raise ValueError("Supply up to 256 known commands")
    return tuple(symbols.index(a) for a in w)


class _Meter:
    def __init__(self, alphabet, observe, budget, price, objective):
        self.alphabet = alphabet
        self.observe = observe
        self.budget = self.limit = budget
        self.price = price
        self.objective = objective
        self.spent = 0
        self.cache = {}
        self.prices = {}
        self.log = []
        self.noise = 0.0
        self.binary = None
        self.confidence = {}
        self.stage = "pilot"
        self.repeats = 1

    def cost(self, w):
        if w not in self.prices:
            x = (
                1
                if self.price is None
                else self.price(tuple(self.alphabet[j] for j in w))
            )
            if type(x) is not int or not 1 <= x <= 1000000:
                raise ValueError("Prices must be positive integers")
            self.prices[w] = x
        return self.prices[w]

    def sample(self, w):
        cost = self.cost(w)
        if len(w) > 256 or self.spent + cost > min(self.limit, self.budget):
            raise _Stop("budget")
        self.spent += cost
        y = self.observe(tuple(self.alphabet[j] for j in w))
        if not isinstance(y, Real) or not isfinite(y) or abs(y) > 1e6:
            raise ValueError("Need a finite scalar response within ±1e6")
        if (self.binary or self.objective == "binary") and y not in (0, 1):
            raise ValueError("Binary task requires 0 or 1")
        self.log.append(
            dict(stage=self.stage, steps=list(w), cost=cost, value=float(y))
        )
        self.cache.setdefault(w, []).append(float(y))
        return float(y)

    def pilot(self, k, rng):
        probes = [()] + [(j,) for j in range(k)]
        while len(probes) < 12:
            w = tuple(rng.integers(k, size=int(rng.integers(2, 7))).tolist())
            if w not in probes:
                probes.append(w)
        raw = np.array([[self.sample(w) for _ in range(5)] for w in probes])
        self.binary = self.objective == "binary" or (
            self.objective == "auto" and bool(np.isin(raw, (0.0, 1.0)).all())
        )
        if self.binary:
            a = raw.sum(1)
            discord = float((a * (5 - a)).mean() / 10)
            self.noise = (
                min(0.32, max(0.04, (1 - np.sqrt(max(0.0, 1 - 2 * discord))) / 2))
                if discord
                else 0.0
            )
        else:
            self.noise = float(np.mean(raw.var(axis=1, ddof=1)) ** 0.5)
            if self.noise < 1e-10:
                self.noise = 0.0
            self.repeats = 2 if self.noise else 1

    def ask(self, w):
        if self.binary and self.noise and self.repeats == 1:
            while True:
                values = self.cache.get(w, [])
                diff = int(2 * sum(values) - len(values))
                rate = max(self.noise, 0.14)
                odds = ((1 - rate) / rate) ** (-abs(diff))
                p = float(1 / (1 + odds))
                if p >= 0.9995 or (len(values) >= 21 and diff):
                    self.confidence[w] = p
                    return int(diff > 0)
                self.sample(w)
        while len(self.cache.get(w, [])) < self.repeats:
            self.sample(w)
        value = float(np.mean(self.cache[w]))
        return int(value >= 0.5) if self.binary else value


def _draw(rng, k, seen, lo, hi, n):
    out = []
    for _ in range(n * 100):
        w = tuple(rng.integers(k, size=int(rng.integers(lo, hi + 1))).tolist())
        if w not in seen:
            seen.add(w)
            out.append(w)
            if len(out) == n:
                return out
    raise _Stop("insufficient distinct probes")


def _evaluate(model, words, values, binary):
    scores = _predictions(model, words)
    if not np.isfinite(scores).all():
        return 1e12
    if binary:
        return float(np.mean((scores >= 0.5) != values))
    return float(np.sqrt(np.mean((scores - values) ** 2)))


def _checks(m, p, words):
    v = np.array([m.sample(w) for w in words])
    loss = _evaluate(p, words, v, m.binary)
    if m.binary:
        allowed = min(0.30, m.noise + 2 * np.sqrt(m.noise * (1 - m.noise) / len(words)))
        ok = (
            loss <= allowed
            and len(np.unique(v)) == 2
            and loss < min(v.mean(), 1 - v.mean())
        )
    else:
        allowed = max(1e-7, 1.6 * m.noise, 0.12 * float(v.std()))
        ok = loss <= allowed and loss < 0.55 * v.std() and v.std() > 1e-8
    return dict(n=len(words), loss=loss, allowed=float(allowed), passed=bool(ok))


def _choose(models, words, v, binary):
    rows = []
    for model in models:
        loss = _evaluate(model, words, v, binary)
        size = model["dimension"]
        pars = sum(np.asarray(m).size for m in model.get("maps", [])) or size
        if model["family"] == "curve":
            pars = sum(2 * len(x) for x, y in model["knots"])
        rows.append(
            dict(
                family=model["family"],
                dimension=size,
                parameters=pars,
                loss=loss,
                view=model.get("view"),
                penalty=model.get("penalty"),
            )
        )
    # Favor compact explanations when errors are numerically equal.
    index = min(
        range(len(rows)),
        key=lambda i: (round(rows[i]["loss"], 9), rows[i]["parameters"], i),
    )
    return index, rows


class SystemModel:
    """A private, checked receiver with optional cumulative finite-state commands."""

    def __init__(self, symbols, record):
        self._symbols = tuple(symbols)
        self._record = deepcopy(record)
        self._stamp = _seal([self._symbols, self._record])

    @property
    def symbols(self):
        return self._symbols

    @property
    def accepted(self):
        return self._record["accepted"]

    @property
    def report(self):
        return deepcopy(self._record)

    def verify(self):
        if self._stamp != _seal([self._symbols, self._record]):
            raise ValueError("System record changed")
        return True

    def explain(self):
        self.verify()
        r = self._record
        msg = f"{r['calls']} calls, {r['spent']}/{r['budget']} units. "
        if not self.accepted:
            return msg + "Abstain due to " + ", ".join(r["reasons"]) + "."
        p = r["model"]
        unit = "states" if p["family"] == "finite" else "coordinates"
        return msg + f"Use {p['family']} with {p['dimension']} {unit}."

    def predict_many(self, rows):
        self.verify()
        if not isinstance(rows, (list, tuple)) or len(rows) > 4096:
            raise ValueError("Use a batch of up to 4096 sequences")
        inputs = [_sequence(self._symbols, w) for w in rows]
        if not self.accepted:
            return [None] * len(rows)
        out = _predictions(self._record["model"], inputs)
        return [
            self._answer(v) if len(w) <= self._record["horizon"] else None
            for v, w in zip(out, inputs)
        ]

    def _answer(self, v):
        if v is None or not isfinite(v):
            return None
        return int(v >= 0.5) if self._record["binary"] else float(v)

    def predict(self, steps, *, trace=False):
        self.verify()
        w = _sequence(self._symbols, steps)
        if not self.accepted or len(w) > self._record["horizon"]:
            return dict(answer=None, states=None)
        out, states = _execute(self._record["model"], w, trace)
        return dict(answer=self._answer(out), states=states)

    def operations(self):
        """Describe each estimated action in the selected predictive representation."""
        self.verify()
        if not self.accepted:
            return {}
        p = self._record["model"]
        out = {}
        for i, symbol in enumerate(self.symbols):
            if p["family"] == "finite":
                targets = [row[i] for row in p["next"]]
                count = len(set(targets))
                kind = (
                    "reset"
                    if count == 1
                    else "merge" if count < len(targets) else "permutation"
                )
                out[symbol] = dict(kind=kind, image_size=count, targets=targets)
            elif p["family"] == "curve":
                out[symbol] = dict(kind="curve", knots=p["knots"][i])
            elif p["family"] == "grid":
                out[symbol] = dict(
                    kind="isometry", matrix=p["program"]["operators"][str(i)]
                )
            else:
                m = np.asarray(p["maps"][i])
                n = p["dimension"]
                degree = (
                    2
                    if np.any(abs(m[n + 1 :]) > 1e-7)
                    else 1 if np.any(abs(m[1:]) > 1e-7) else 0
                )
                out[symbol] = dict(
                    kind=("reset", "affine", "quadratic")[degree],
                    degree=degree,
                    coefficients=m.tolist(),
                )
        return deepcopy(out)

    def ground(self, phrases, *, observe, budget, cost=None, seed=40):
        """Learn named commands through their effects on reachable states."""
        from .system_grounding import ground

        return ground(self, phrases, observe, budget, cost, seed)


def identify_system(
    symbols,
    observe,
    *,
    budget=2400,
    cost=None,
    objective="auto",
    seed=40,
    max_states=20,
    horizon=64,
    expand=False,
):
    """Learn a predictor. Each observe(tuple) must reset the system and return one scalar."""
    if type(expand) is not bool:
        raise ValueError("expand must be a boolean")
    return _identify(
        symbols,
        observe,
        budget,
        cost,
        objective,
        seed,
        max_states,
        "expanded" if expand else "auto",
        horizon,
    )


def _identify(
    symbols, observe, budget, cost, objective, seed, max_states, policy, horizon=64
):
    alphabet = _symbols(symbols)
    if not callable(observe) or (cost is not None and not callable(cost)):
        raise ValueError("Use observation and optional price callbacks")
    if (
        type(budget) is not int
        or not 1 <= budget <= 20000
        or type(seed) is not int
        or not 0 <= seed < 2**32
        or type(horizon) is not int
        or not 32 <= horizon <= 256
        or type(max_states) is not int
        or not 2 <= max_states <= 48
    ):
        raise ValueError("Invalid budget, seed or state cap")
    if objective not in ("auto", "binary", "value"):
        raise ValueError("Use auto, binary or value")
    k = len(alphabet)
    start = perf_counter()
    m = _Meter(alphabet, observe, budget, cost, objective)
    rng = np.random.default_rng(seed)
    report = dict(
        schema="origami.system/1",
        symbols=list(alphabet),
        seed=seed,
        budget=budget,
        objective=objective,
        policy=policy,
        max_states=max_states,
        horizon=horizon,
    )
    models = []
    reasons = []
    choice = None
    try:
        m.pilot(k, rng)
        if policy == "votes" and m.noise:
            m.repeats = 5 if m.binary else 2
        m.stage = "discovery"
        m.limit = max(m.spent, round(0.69 * budget) - max(0, horizon - 64) * 3)
        priced = policy != "unpriced"

        def fee(w):
            if w in m.cache:
                return 0
            return m.cost(w) if priced else 1

        if m.binary and policy in ("auto", "expanded", "unpriced", "votes", "grid"):
            old = m.limit
            m.limit = min(old, max(m.spent, int(0.21 * budget)))
            p, report["grid"] = _grid(k, m.ask, seed)
            m.limit = old
            if p is not None:
                models.append(p)

        def screen(w, expected):
            if not m.noise or w in m.cache:
                return False
            return m.sample(w) == expected

        if m.binary and policy in (
            "auto",
            "expanded",
            "unpriced",
            "votes",
            "finite",
            "standard",
        ):
            p, report["splits"] = _finite(
                k,
                m.ask,
                fee,
                np.random.default_rng(seed + 1),
                max_states,
                priced and policy != "standard",
                screen=screen if policy != "votes" else None,
                enhanced=policy != "standard",
            )
            if p is not None:
                models.append(p)
        if policy == "linear" or (not m.binary and policy not in ("finite", "grid")):
            forms, report["equations"] = _equations(
                k,
                m.ask,
                fee,
                np.random.default_rng(seed + 2),
                linear_only=policy == "linear",
                compressed=policy == "standard",
                priced=priced,
            )
            models.extend(forms)
        if policy in ("expanded", "interp") and not m.binary:
            from .response_curves import curves

            if policy == "interp":
                models.clear()
            models.extend(curves(k, m.cache, baseline=policy == "interp"))
        if not models:
            raise _Stop("no supported candidate")
        m.limit = budget
        seen = set(m.cache)
        m.stage = "selection"
        dev = _draw(rng, k, seen, 8, 16, 32)
        labels = np.array([m.sample(w) for w in dev])
        idx, report["selection"] = _choose(models, dev, labels, m.binary)
        choice = models[idx]
        report["selected"] = idx
        for name, low, high, n in (
            ("verification", 14, 24, 48),
            ("protected", 5, 12, 32),
        ):
            m.stage = name
            if name == "verification":
                words = (
                    _draw(rng, k, seen, low, high, n - 16)
                    + _draw(rng, k, seen, max(25, horizon // 2), horizon, 12)
                    + _draw(rng, k, seen, horizon, horizon, 4)
                )
            else:
                words = _draw(rng, k, seen, low, high, n)
            check = _checks(m, choice, words)
            report[name] = check
            if not check["passed"]:
                reasons.append(name)
    except _Stop as err:
        reasons.append(str(err))
    report.update(
        binary=m.binary,
        noise=float(m.noise),
        calls=len(m.log),
        spent=m.spent,
        observations=m.log,
        posterior_min=min(m.confidence.values(), default=None),
        accepted=not reasons,
        reasons=reasons,
        model=choice if not reasons else None,
        seconds=perf_counter() - start,
    )
    return SystemModel(alphabet, report)
