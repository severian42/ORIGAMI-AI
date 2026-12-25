"""Extend an accepted predictive model with the effects of named commands."""

from __future__ import annotations
from copy import deepcopy
from time import perf_counter
import numpy as np
from .discovery import _name
from .identification import _Meter, SystemModel
from .system_models import _Stop, _features, _linear_fit, _execute, _predictions


class GroundingTrial:
    """On rejection model is the unchanged parent. Publication is never implicit."""

    def __init__(self, model, report):
        self._model = model
        self._report = deepcopy(report)

    @property
    def accepted(self):
        return self._report["accepted"]

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def model(self):
        return self._model


def _finite_action(p, j, m):
    # A named operation is an unknown map on the entire reachable quotient.
    # Pick the continuation that best divides the live hypotheses per unit cost.
    discovered = []
    for path in p["access"]:
        word = tuple(path) + (j,)
        candidates = list(range(p["dimension"]))
        while len(candidates) > 1:
            best = None
            for col, suffix in enumerate(p["experiments"]):
                n = sum(p["profiles"][c][col] for c in candidates)
                if not 0 < n < len(candidates):
                    continue
                q = word + tuple(suffix)
                value = min(n, len(candidates) - n) / m.cost(q)
                if best is None or best[0] < value:
                    best = (value, q, col)
            if best is None:
                raise _Stop("inseparable profiles")
            bit = m.ask(best[1])
            candidates = [c for c in candidates if p["profiles"][c][best[2]] == bit]
        discovered.append(candidates[0])
    for edge, v in zip(p["next"], discovered):
        edge.append(v)
    p["merging"].append(len(set(discovered)) < len(discovered))


def _value_action(p, j, m, rng):
    # Estimate the successor in the original observable chart. Promote old
    # affine maps with exactly zero quadratic coefficients when needed.
    k = len(p["center"]) - 1
    count = max(32, (p["dimension"] + 1) * (p["dimension"] + 2))
    observed = set()
    suffix = [()] + [(a,) for a in range(k)]
    x = []
    y = []
    for _ in range(1000):
        word = tuple(rng.integers(j, size=int(rng.integers(0, 10))).tolist())
        if word in observed:
            continue
        observed.add(word)
        _, states = _execute(p, word, True)
        if len(states) != len(word) + 1 or not np.isfinite(states[-1]).all():
            raise _Stop("unstable parent")
        x.append(states[-1])
        h = np.array([m.ask(word + (j,) + s) for s in suffix])
        y.append(((h - p["center"]) / p["scale"]) @ np.asarray(p["basis"]))
        if len(x) >= count:
            break
    if len(x) < count:
        raise _Stop("insufficient prefixes")
    x = np.array(x)
    y = np.array(y)
    choices = []
    cut = 3 * len(x) // 4
    for degree in (1, 2):
        f = _features(x, degree)
        if np.linalg.matrix_rank(f[:cut]) != f.shape[1]:
            continue
        for lam in (0.0, 0.001):
            w = _linear_fit(f[:cut], y[:cut], lam)
            loss = float(np.mean((f[cut:] @ w - y[cut:]) ** 2))
            if np.isfinite(loss):
                choices.append((round(loss, 12), degree, lam))
    if not choices:
        raise _Stop("unobserved directions")
    _, degree, lam = min(choices)
    old = p["degree"]
    p["degree"] = max(old, degree)
    if p["degree"] == 2:
        p["family"] = "quadratic"
        count = _features(x, 2).shape[1]
        if old == 1:
            p["maps"] = [
                np.pad(a, ((0, count - len(a)), (0, 0))).tolist() for a in p["maps"]
            ]
    w = _linear_fit(_features(x, degree), y, lam)
    if not np.isfinite(w).all() or np.max(np.abs(w)) > 1e6:
        raise _Stop("unstable new map")
    p["maps"].append(np.pad(w, ((0, len(p["maps"][0]) - len(w)), (0, 0))).tolist())


def _check(p, j, m, rng, horizon):
    # Force the new operation at the very end and inside mixed compositions.
    # Include every prior generation of the command vocabulary.
    words = []
    used = set(m.cache)
    for i in range(500):
        n = int(rng.integers(5, min(horizon, 20) + 1))
        w = rng.integers(j + 1, size=n).tolist()
        w[-1 if i % 2 else int(rng.integers(n))] = j
        word = tuple(w)
        if word in used:
            continue
        words.append(word)
        used.add(word)
        if len(words) == 32:
            break
    if len(words) != 32:
        raise _Stop("missing confirmation")
    v = np.array([m.ask(w) for w in words])
    forecast = _predictions(p, words)
    if not np.isfinite(forecast).all():
        raise _Stop("unstable composition")
    if m.binary:
        return bool(np.array_equal(forecast, v))
    return bool(
        np.sqrt(np.mean((forecast - v) ** 2))
        <= max(1e-7, 2 * m.noise, 0.10 * float(v.std()))
    )


def ground(parent, phrases, observe, budget, cost, seed):
    parent.verify()
    if not parent.accepted:
        raise ValueError("Need an accepted receiver")
    original = parent.report
    p = deepcopy(original["model"])
    if p["family"] in ("grid", "curve") or (
        original["binary"] and p["family"] != "finite"
    ):
        raise ValueError(
            "Use a finite or continuous predictive model for command discovery"
        )
    if (
        not isinstance(phrases, (list, tuple))
        or not 1 <= len(phrases) <= 12
        or not all(map(_name, phrases))
    ):
        raise ValueError("Supply 1–12 new command names")
    names = parent.symbols + tuple(phrases)
    if len(names) > 64 or len(set(names)) != len(names):
        raise ValueError("Use unique names and at most 64 total commands")
    if (
        type(seed) is not int
        or not 0 <= seed < 2**32
        or type(budget) is not int
        or not 1 <= budget <= 20000
        or not callable(observe)
        or (cost is not None and not callable(cost))
    ):
        raise ValueError("Use a valid observation interface, price, budget and seed")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    m = _Meter(names, observe, budget, cost, original["objective"])
    m.binary = original["binary"]
    m.noise = original["noise"]
    if m.noise and not m.binary:
        m.repeats = 2
    reasons = []
    try:
        for j in range(len(parent.symbols), len(names)):
            m.stage = "ground"
            if m.binary:
                _finite_action(p, j, m)
            else:
                _value_action(p, j, m, rng)
            m.stage = "confirmation"
            if not _check(p, j, m, rng, original["horizon"]):
                raise _Stop("command verification")
        # Preserve behavior by construction. No old table entry or old
        # coefficient may be replaced, even when increasing polynomial degree.
        old = original["model"]
        if m.binary:
            if any(a != b[: len(a)] for a, b in zip(old["next"], p["next"])):
                raise ArithmeticError("Prior commands changed")
        else:
            for a, b in zip(old["maps"], p["maps"]):
                if a != b[: len(a)] or np.any(b[len(a) :]):
                    raise ArithmeticError("Prior commands changed")
    except _Stop as exc:
        reasons.append(str(exc))
    report = dict(
        accepted=not reasons,
        reasons=reasons,
        commands=list(phrases),
        seed=seed,
        budget=budget,
        spent=m.spent,
        calls=len(m.log),
        observations=m.log,
        seconds=perf_counter() - start,
    )
    if reasons:
        return GroundingTrial(parent, report)
    record = dict(
        original,
        model=p,
        symbols=list(names),
        grounding=[*original.get("grounding", []), report],
        spent=original["spent"] + m.spent,
        budget=original["budget"] + budget,
        calls=original["calls"] + len(m.log),
        seconds=original["seconds"] + report["seconds"],
    )
    return GroundingTrial(SystemModel(names, record), report)
