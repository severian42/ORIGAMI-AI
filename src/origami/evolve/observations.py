"""Joint observation discovery for deterministic finite receivers with noisy reads."""

from __future__ import annotations
from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from time import perf_counter
import numpy as np

from .identification import _symbols, _sequence, _draw
from .discovery import _name, _seal
from .system_models import _Stop, _table, _separate, _execute
from .observation_rules import select, decode
from .observation_plan import plan, run_plan


def _bit(v):
    if not isinstance(v, (Real, np.bool_)) or v not in (0, 1):
        raise ValueError("Each observation and task answer must be a bit")
    return int(v)


def _price(x):
    if type(x) is not int or not 1 <= x <= 1000000:
        raise ValueError("Supply positive integer prices up to 1000000")
    return x


def _pack(signs):
    return sum(x << i for i, x in enumerate(signs))


def _bits(code, n):
    return tuple((code >> i) & 1 for i in range(n))


class _Access:
    def __init__(self, symbols, names, prices, observe, target, task_price, base, cap):
        self.symbols = symbols
        self.names = names
        self.prices = prices
        self.observe = observe
        self.target = target
        self.task_price = task_price
        self.base = base
        self.cap = cap
        self.spent = 0
        self.seen = set()
        self.log = []
        self.phase = "survey"
        self.fees = {}

    def cost(self, word, ids):
        if word not in self.fees:
            self.fees[word] = (
                _price(self.base(tuple(self.symbols[i] for i in word)))
                if self.base is not None
                else 1
            )
        return self.fees[word] + (
            self.task_price if ids is None else sum(self.prices[i] for i in ids)
        )

    def read(self, word, ids):
        if len(word) > 256:
            raise _Stop("experiment too long")
        cost = self.cost(word, ids)
        if self.spent + cost > self.cap:
            raise _Stop("observation budget")
        self.spent += cost
        self.seen.add(word)
        w = tuple(self.symbols[i] for i in word)
        if ids is None:
            value = _bit(self.target(w))
        else:
            requested = tuple(self.names[i] for i in ids)
            raw = self.observe(w, requested)
            if not isinstance(raw, Mapping) or set(raw) != set(requested):
                raise ValueError(
                    "Return exactly the requested sensor names from a simultaneous reading"
                )
            value = [_bit(raw[key]) for key in requested]
        self.log.append(
            dict(
                phase=self.phase,
                steps=list(word),
                ports=None if ids is None else list(ids),
                value=value,
                cost=cost,
            )
        )
        return value


def _survey(m, rng, order, policy, report):
    k = len(m.symbols)
    words = [()] + [(a,) for a in range(k)]
    seen = set(words)
    words += _draw(rng, k, seen, 2, 12, 44 - len(words))
    words += _draw(rng, k, seen, 7, 19, 24)
    ids = tuple(range(len(m.names)))
    # Each repeat is a new synchronized snapshot. Selection sees no task answer.
    data = np.array([[m.read(w, ids) for _ in range(3)] for w in words], dtype=int)
    rules, counts = select(data, m.prices, order, 44, policy)
    report.update(screened_by_order=counts, rules=rules)
    if not rules:
        raise _Stop("no reproducible distinction")
    ports = tuple(sorted({i for r in rules for i in r["indices"]}))
    report["selected"] = [m.names[i] for i in ports]
    noisy = max(r["within"] for r in rules)
    margin = 1 if noisy == 0 else 3 if noisy < 0.095 else 5
    report["vote_margin"] = margin
    cache = {}

    def measurement(w, initial=()):
        votes = [0] * len(rules)

        def vote(row):
            for j, bit in enumerate(decode(rules, row)):
                votes[j] += 2 * bit - 1

        for row in initial:
            vote(row)
        n = len(initial)
        while min(map(abs, votes)) < margin:
            if n >= 19:
                raise _Stop("uncertain observation")
            vote(dict(zip(ports, m.read(w, ports))))
            n += 1
        return _pack(v > 0 for v in votes)

    m.phase = "confirmation"
    for w, rows in zip(words, data.tolist()):
        cache[w] = measurement(w, rows)
    return cache, ports, measurement


def _infer(m, cache, ports, measure, limit, report, adaptive):
    """Learn an executable table using distinguishing suffixes of observed histories."""
    m.phase = "reconstruction"
    k = len(m.symbols)
    suffixes = [()]

    def get(w):
        if w not in cache:
            cache[w] = measure(w)
        return cache[w]

    def fee(w):
        return 0 if w in cache else m.cost(w, ports)

    report["refinements"] = []
    for _ in range(limit):
        p = _table(k, suffixes, get, limit)
        mismatches = [w for w, y in cache.items() if _execute(p, w)[0] != y]
        if not mismatches:
            return p
        if not adaptive:
            raise _Stop("current readings alias histories")
        w = min(mismatches, key=lambda w: (len(w), w))
        t = _separate(p, w, get, fee, True)
        if t in suffixes:
            raise _Stop("contradictory distinction")
        report["refinements"].append(
            dict(history=list(w), suffix=list(t), states=p["dimension"])
        )
        suffixes.append(t)
    raise _Stop("unresolved distinction")


class ObservationModel:
    """A checked local finite program. Predictions never call the experiment callbacks."""

    def __init__(self, record):
        self._record = deepcopy(record)
        self._stamp = _seal(record)

    @property
    def accepted(self):
        return self._record["accepted"]

    @property
    def report(self):
        return deepcopy(self._record)

    @property
    def selected(self):
        return tuple(self._record["selected"]) if self.accepted else ()

    def verify(self):
        if _seal(self._record) != self._stamp:
            raise ValueError("Observation record changed")
        return True

    def explain(self):
        self.verify()
        r = self._record
        lead = f"{r['spent']}/{r['budget']} units, {r['target_calls']} target calls. "
        if not self.accepted:
            return lead + "Abstain due to " + ", ".join(r["reasons"]) + "."
        return (
            lead
            + f"{r['model']['dimension']} predictive states. Read {', '.join(self.selected)}."
        )

    def signature(self, readings):
        """Decode one snapshot. The caller must keep channels synchronized."""
        self.verify()
        if not self.accepted:
            return None
        if not isinstance(readings, Mapping) or not set(self.selected) <= set(readings):
            raise ValueError("Need all selected sensors")
        r = self._record
        return decode(
            r["rules"],
            {
                i: _bit(readings[name])
                for i, name in enumerate(r["sensors"])
                if name in self.selected
            },
        )

    def _run(self, word, trace):
        r = self._record
        if not self.accepted or len(word) > r["horizon"]:
            return dict(answer=None, signature=None, states=None)
        p = r["model"]
        z = 0
        path = [z] if trace else None
        for i in word:
            z = p["next"][z][i]
            if trace:
                path.append(z)
        sig = _bits(p["output"][z], len(r["rules"]))
        answer = p["task"][z] if r["has_target"] else sig
        return dict(answer=answer, signature=sig, states=path)

    def predict(self, steps, *, trace=False):
        self.verify()
        return self._run(_sequence(self._record["symbols"], steps), trace)

    def predict_many(self, rows):
        self.verify()
        if not isinstance(rows, (list, tuple)) or len(rows) > 4096:
            raise ValueError("Use up to 4096 sequences")
        return [
            self._run(_sequence(self._record["symbols"], w), False)["answer"]
            for w in rows
        ]

    def diagnose(self, observe, *, budget, cost=None):
        """Identify the task bit at a repeatable unknown start. No target calls."""
        self.verify()
        r = self._record
        if not self.accepted or not r["has_target"]:
            raise ValueError("Need an accepted model with a target")
        if (
            type(budget) is not int
            or not 1 <= budget <= 100000
            or not callable(observe)
            or (cost is not None and not callable(cost))
        ):
            raise ValueError("Supply a positive bounded allowance and callbacks")
        m = _Access(
            r["symbols"],
            r["sensors"],
            r["prices"],
            observe,
            None,
            r["target_cost"],
            cost,
            budget,
        )
        m.phase = "diagnosis"
        return run_plan(r["plan"], r["rules"], r["vote_margin"], m)

    def audit(self, target, *, budget, cost=None, depth=2):
        """Check alternate paths with fresh task queries. No refit or mutation.

        Return a witness, a budget refusal, or a pass for the finite probe set.
        Budgets and receipts are separate from the original discovery run.
        """
        from itertools import product

        self.verify()
        r = self._record
        if not self.accepted or not r["has_target"]:
            raise ValueError("Need an accepted model with a target")
        if (
            type(budget) is not int
            or not 1 <= budget <= 100000
            or not callable(target)
            or (cost is not None and not callable(cost))
            or type(depth) is not int
            or not 1 <= depth <= 3
        ):
            raise ValueError(
                "Supply target, budget, optional price and a depth from 1 to 3"
            )
        m = _Access(
            r["symbols"],
            r["sensors"],
            r["prices"],
            None,
            target,
            r["target_cost"],
            cost,
            budget,
        )
        m.phase = "conformance"
        done = {tuple(a["steps"]) for a in r["observations"] if a["ports"] is None}
        p = r["model"]
        witness = None

        def probes():
            for k in range(1, depth + 1):
                for path in p["access"]:
                    for ext in product(range(len(r["symbols"])), repeat=k):
                        for t in p["experiments"]:
                            w = tuple(path) + ext + tuple(t)
                            if w not in done and len(w) <= r["horizon"]:
                                done.add(w)
                                yield w

        reason = None
        try:
            for w in probes():
                expected = self._run(w, False)["answer"]
                actual = m.read(w, None)
                if expected != actual:
                    witness = dict(
                        steps=[r["symbols"][j] for j in w],
                        expected=expected,
                        actual=actual,
                    )
                    raise _Stop("counterexample")
            if not m.log:
                raise _Stop("no fresh checks")
        except _Stop as exc:
            reason = str(exc)
        return dict(
            passed=reason is None,
            reason=reason,
            witness=witness,
            depth=depth,
            spent=m.spent,
            budget=budget,
            observations=m.log,
        )

    def operations(self):
        self.verify()
        if not self.accepted:
            return {}
        p = self._record["model"]
        result = {}
        for i, name in enumerate(self._record["symbols"]):
            targets = [row[i] for row in p["next"]]
            size = len(set(targets))
            result[name] = dict(
                targets=targets,
                kind=(
                    "reset"
                    if size == 1
                    else "merge" if size < len(targets) else "permutation"
                ),
            )
        return result


def discover_observations(
    symbols,
    sensors,
    observe,
    *,
    target=None,
    budget=7200,
    target_cost=64,
    cost=None,
    max_order=3,
    max_states=20,
    horizon=64,
    seed=41,
):
    """Discover binary observations and a finite program. See docs/OBSERVATION41.md.

    sensors maps names to fees. observe(steps, requested) returns one mapping.
    Optional target(steps) supplies the task bit only after discovery. Each call
    costs the reset price cost(steps) plus the port prices or target_cost.
    """
    return _discover(
        symbols,
        sensors,
        observe,
        target=target,
        budget=budget,
        target_cost=target_cost,
        cost=cost,
        max_order=max_order,
        max_states=max_states,
        horizon=horizon,
        seed=seed,
    )


def _discover(
    symbols,
    sensors,
    observe,
    *,
    target=None,
    budget=7200,
    target_cost=64,
    cost=None,
    max_order=3,
    max_states=20,
    horizon=64,
    seed=41,
    policy="joint",
):
    abc = _symbols(symbols)
    if (
        not isinstance(sensors, Mapping)
        or not 1 <= len(sensors) <= 12
        or not all(_name(x) for x in sensors)
    ):
        raise ValueError("Provide 1–12 named sensors with integer prices")
    if (
        not callable(observe)
        or (target is not None and not callable(target))
        or (cost is not None and not callable(cost))
    ):
        raise ValueError("Supply callable observation, optional target and cost")
    if policy not in ("joint", "spectral", "parity", "unpriced", "flat"):
        raise ValueError("Unknown discovery policy")
    for x, lo, hi in [
        (max_order, 1, 3),
        (max_states, 2, 48),
        (budget, 1, 100000),
        (seed, 0, 2**32 - 1),
        (horizon, 32, 256),
    ]:
        if type(x) is not int or not lo <= x <= hi:
            raise ValueError("Invalid order, state cap, seed, budget or horizon")
    names = tuple(sensors)
    prices = tuple(_price(sensors[n]) for n in names)
    m = _Access(abc, names, prices, observe, target, _price(target_cost), cost, budget)
    report = dict(
        schema="origami.observation/1",
        symbols=list(abc),
        sensors=list(names),
        prices=list(prices),
        has_target=target is not None,
        target_cost=target_cost,
        budget=budget,
        seed=seed,
        max_order=max_order,
        max_states=max_states,
        horizon=horizon,
        policy=policy,
        selected=[],
        rules=[],
        reasons=[],
    )
    start = perf_counter()
    rng = np.random.default_rng(seed)
    model = None
    try:
        cache, ports, measure = _survey(m, rng, max_order, policy, report)
        p = _infer(m, cache, ports, measure, max_states, report, policy != "flat")
        if target is not None:
            m.phase = "readout"
            p["task"] = [m.read(tuple(path), None) for path in p["access"]]
        # Verification is terminal. No reuse for training, state splits or retries.
        m.phase = "audit"
        used = set(m.seen)
        checks = (
            _draw(rng, len(abc), used, 4, 12, 8)
            + _draw(rng, len(abc), used, 16, 28, 8)
            + _draw(rng, len(abc), used, 29, horizon, 4)
            + _draw(rng, len(abc), used, horizon, horizon, 4)
        )
        outcomes = []
        for w in checks:
            pred, trace = _execute(p, w, True)
            measured = measure(w)
            y = m.read(w, None) if target is not None else None
            task = p["task"][trace[-1]] if target is not None else None
            outcomes.append(
                dict(
                    steps=list(w),
                    predicted=int(pred),
                    measured=measured,
                    answer=task,
                    target=y,
                )
            )
        report["audit"] = outcomes
        if any(q["answer"] != q["target"] for q in outcomes):
            raise _Stop("task verification")
        if target is not None and len({q["target"] for q in outcomes}) < 2:
            raise _Stop("unconfirmed task contrast")
        if any(q["predicted"] != q["measured"] for q in outcomes):
            raise _Stop("signature verification")
        if len({q["measured"] for q in outcomes}) < 2:
            raise _Stop("unconfirmed observation contrast")
        if target is not None:
            report["plan"] = plan(p, rules=report["rules"], fee=m.cost)
        model = p
    except _Stop as error:
        report["reasons"].append(str(error))
    report.update(
        accepted=model is not None,
        model=model,
        observations=m.log,
        spent=m.spent,
        calls=len(m.log),
        target_calls=sum(r["ports"] is None for r in m.log),
        seconds=perf_counter() - start,
    )
    return ObservationModel(report)
