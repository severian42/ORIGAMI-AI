"""Infer small reversible affine programs from terminal binary checks."""

from __future__ import annotations
from itertools import product
from copy import deepcopy
from time import perf_counter
import numpy as np
from .discovery import _name, _seal


def _maps():
    # Every signed axis permutation and unit-grid offset. No token has a fixed meaning.
    rows = []
    for swap, u, v, a, b in product(
        (0, 1), (-1, 1), (-1, 1), range(-1, 2), range(-1, 2)
    ):
        rows.append((swap, u, v, a, b))
    return np.array(rows, dtype=np.int16)


_OPS = _maps()


def _programs(k):
    return (
        np.indices((2,) + (len(_OPS),) * k, dtype=np.uint8).reshape(k + 1, -1).T.copy()
    )


def _values(candidates, word):
    n = len(candidates)
    x = y = np.zeros(n, np.int16)
    for a, b in zip(word, word[::-1]):
        idx = (
            candidates[:, 1 + a]
            if a == b
            else np.where(candidates[:, 0], candidates[:, 1 + b], candidates[:, 1 + a])
        )
        swap, u, v, dx, dy = _OPS[idx].T
        x, y = np.where(swap, y, x) * u + dx, np.where(swap, x, y) * v + dy
    return x


def _words(k, depth):
    return [s for n in range(depth + 1) for s in product(range(k), repeat=n)]


def _unique(candidates, words):
    # Two 3-state linear representations (including a reversed product) differ
    # in dimension at most 6. Agreement through length 5 implies scalar equality.
    if not len(candidates):
        return False
    # A subset can refute equivalence, never certify it for the whole set.
    if len(candidates) > 256 and not _unique(candidates[:256], words):
        return False
    for s in words:
        v = _values(candidates, s)
        if not np.all(v == v[0]):
            return False
    return True


def _alphabet(symbols):
    if (
        not isinstance(symbols, (tuple, list))
        or len(symbols) not in (2, 3)
        or not all(map(_name, symbols))
        or len(set(symbols)) != len(symbols)
    ):
        raise ValueError("Use two or three distinct nonempty command names")
    return tuple(symbols)


def _sequence(symbols, word):
    if (
        not isinstance(word, (list, tuple))
        or len(word) > 256
        or not all(_name(s) and s in symbols for s in word)
    ):
        raise ValueError("Expected a known command list of at most 256 steps")
    return tuple(symbols.index(v) for v in word)


def _label(v):
    if type(v) not in (int, bool) or v not in (0, 1):
        raise ValueError("The verifier must return a binary label")
    return int(v)


def _panel(symbols, rows, seen, *, audit=True):
    if (
        not isinstance(rows, (tuple, list))
        or not (8 if audit else 1) <= len(rows) <= 4096
    ):
        raise ValueError("Need 8–4096 audit rows or 1–4096 observations")
    table = {}
    for r in rows:
        if not isinstance(r, dict):
            raise ValueError("Expected a steps and y record")
        s = _sequence(symbols, r.get("steps"))
        if s in seen or s in table:
            raise ValueError("Repeated or overlapping sequence")
        if not audit and len(s) > 16:
            raise ValueError("Discovery supports up to 16 steps")
        table[s] = _label(r.get("y"))
    if audit and len(set(table.values())) != 2:
        raise ValueError("Audit panels must include both outcomes")
    seen.update(table)
    return table


def _matrix(row):
    swap, u, v, x, y = map(int, _OPS[row])
    return (
        [[0, u, x], [v, 0, y], [0, 0, 1]] if swap else [[u, 0, x], [0, v, y], [0, 0, 1]]
    )


def _program(symbols, code):
    return dict(
        direction="reverse" if code[0] else "forward",
        operators={a: _matrix(i) for a, i in zip(symbols, code[1:])},
    )


def _run(program, steps, trace=False):
    x = y = 0
    path = [[x, y]]
    for a in steps[::-1] if program["direction"] == "reverse" else steps:
        (u, v, dx), (w, z, dy), _ = program["operators"][a]
        x, y = u * x + v * y + dx, w * x + z * y + dy
        if trace:
            path.append([x, y])
    return dict(answer=int(x > 0), coordinate=x, states=path if trace else None)


def _select(pool, candidates, rng):
    sample = (
        candidates
        if len(candidates) <= 384
        else candidates[rng.choice(len(candidates), 384, replace=False)]
    )
    # A split near 50:50 removes the most alternatives in expectation.
    indices = rng.choice(len(pool), min(64, len(pool)), replace=False)
    best, index = -1, None
    for i in indices:
        yes = int((_values(sample, pool[i]) > 0).sum())
        merit = min(yes, len(sample) - yes)
        if merit > best:
            best, index = merit, int(i)
    return index


def _learn(k, observed, *, ask=None, budget=32, seed=39, active=True):
    start = perf_counter()
    hypotheses = _programs(k)
    initial = len(hypotheses)
    witness = _words(k, 5)
    pool = witness[1:].copy()
    rng = np.random.default_rng(seed)
    trace = []
    unique = False

    def check(s, y):
        nonlocal hypotheses
        hypotheses = hypotheses[(_values(hypotheses, s) > 0) == y]
        trace.append(dict(word=list(s), label=y, survivors=len(hypotheses)))

    if ask is not None:
        for _ in range(min(budget, len(pool))):
            i = (
                _select(pool, hypotheses, rng)
                if active
                else int(rng.integers(len(pool)))
            )
            w = pool.pop(i)
            check(w, _label(ask(w)))
            if not len(hypotheses):
                break
            unique = _unique(hypotheses, witness)
            if unique:
                break
    else:
        for s in sorted(observed, key=lambda x: (len(x), x)):
            check(s, observed[s])
            if not len(hypotheses):
                break
        unique = _unique(hypotheses, witness)
    return (hypotheses[0] if unique else None), dict(
        search_space=initial,
        survivors=len(hypotheses),
        identified=bool(unique),
        checks=len(trace),
        trace=trace,
        seconds=perf_counter() - start,
    )


class DynamicsReceiver:
    """Verified terminal classifier. Coordinates are internal, never calibrated distances."""

    def __init__(self, symbols, report):
        self._symbols = tuple(symbols)
        self._report = deepcopy(report)
        self._stamp = _seal([self._symbols, self._report])

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def accepted(self):
        return self._report["accepted"]

    @property
    def symbols(self):
        return self._symbols

    def verify(self):
        if self._stamp != _seal([self._symbols, self._report]):
            raise ValueError("Dynamics record changed")
        return True

    def explain(self):
        self.verify()
        t = self._report
        return (
            f"{t['checks']} endpoint checks, {t['survivors']} compatible programs. "
            + (
                "Use the verified receiver."
                if self.accepted
                else "Abstain due to " + ", ".join(t["reasons"]) + "."
            )
        )

    def predict(self, steps, *, trace=False):
        self.verify()
        _sequence(self.symbols, steps)
        if not self.accepted:
            return dict(answer=None, coordinate=None, states=None)
        return _run(self._report["program"], steps, trace)

    def distinctions(self):
        """A smallest set of prefix/suffix tests separating commands by their effect."""
        self.verify()
        if not self.accepted:
            raise ValueError("No verified program")
        from itertools import combinations

        tests = []
        for n in range(5):
            for p in product(self.symbols, repeat=n):
                for i in range(n + 1):
                    before, after = p[:i], p[i:]
                    sig = tuple(
                        _run(self._report["program"], before + (a,) + after)["answer"]
                        for a in self.symbols
                    )
                    if len(set(sig)) > 1 and all(sig != s[2] for s in tests):
                        tests.append((before, after, sig))
        for n in (1, 2):
            for batch in combinations(tests, n):
                if len(set(zip(*(s[2] for s in batch)))) == len(self.symbols):
                    return [
                        dict(before=list(a), after=list(b), outcomes=list(z))
                        for a, b, z in batch
                    ]
        raise ValueError("Commands cannot be distinguished within the probe budget")


def discover_dynamics(
    symbols,
    *,
    verification,
    protected,
    observations=None,
    query=None,
    budget=32,
    seed=39,
):
    """Identify a 2D grid action from short final answers. Use one teaching source."""
    symbols = _alphabet(symbols)
    if (observations is None) == (query is None) or (
        query is not None and not callable(query)
    ):
        raise ValueError("Choose observations or a query callable")
    if (
        type(budget) is not int
        or not 1 <= budget <= 128
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid query budget or seed")
    used = set()
    checks = {
        key: _panel(symbols, rows, used)
        for key, rows in (("verification", verification), ("protected", protected))
    }
    if query is not None and any(len(w) <= 5 for w in used):
        raise ValueError("Use audit sequences longer than the discovery pool")
    train = (
        {} if observations is None else _panel(symbols, observations, used, audit=False)
    )

    def ask(indices):
        return query(tuple(symbols[i] for i in indices))

    code, r = _learn(
        len(symbols),
        train,
        ask=ask if query is not None else None,
        budget=budget,
        seed=seed,
    )
    reasons = []
    program = None
    if code is None:
        reasons.append("ambiguous" if r["survivors"] else "inconsistent")
    else:
        program = _program(symbols, code)
        for name, rows in checks.items():
            hits = sum(
                _run(program, [symbols[i] for i in seq])["answer"] == y
                for seq, y in rows.items()
            )
            r[name] = dict(correct=hits, total=len(rows))
            if hits != len(rows):
                reasons.append(name)
    r.update(
        schema="origami.dynamics/1",
        symbols=list(symbols),
        program=None if reasons else program,
        accepted=not reasons,
        reasons=reasons,
        selection="adaptive" if query is not None else "provided",
        seed=seed,
        observations=len(train),
        budget=budget if query is not None else None,
    )
    return DynamicsReceiver(symbols, r)
