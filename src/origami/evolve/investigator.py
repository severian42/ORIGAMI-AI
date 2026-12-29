"""Finite, typed, deterministic experiments. No model, loader or code execution."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
import json
from typing import Callable


def _name(value):
    if type(value) is not str or not value.strip() or len(value) > 128:
        raise ValueError("Use nonempty names of at most 128 characters")
    return value


def _bounded(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer from {low} to {high}")
    return value


def _pack(value):
    # Tags are implicit in canonical JSON. No silent bool/int, tuple/list or NaN collisions.
    def check(v, depth=0):
        if type(v) is list and depth < 2 and len(v) <= 256:
            for x in v:
                check(x, depth + 1)
        elif type(v) is int and v.bit_length() <= 63:
            return
        elif type(v) is str and len(v) <= 1024:
            return
        elif type(v) is not bool and v is not None:
            raise ValueError("Expected short strings, booleans, small integers, null or lists")

    check(value)
    text = json.dumps(value, separators=(",", ":"), allow_nan=False)
    if len(text) > 4096:
        raise ValueError("An answer exceeds 4096 encoded characters")
    return text


@dataclass(frozen=True)
class Question:
    key: str
    cost: int
    worst_remaining: int
    separated_pairs: int
    outcomes: int


@dataclass(frozen=True)
class _Table:
    profiles: tuple
    costs: object
    probes: object
    sources: object


class Investigator:
    """Ask which observation distinguishes a finite set of response profiles.

    profiles[rule][question] is a predicted answer, never a label. Calls to
    observe or run return new sessions. Each branch has its own budget.
    """

    __slots__ = ("_table", "_live", "_history", "_budget", "_limit", "_failure")

    def __init__(self, profiles, *, costs=None, budget=8, max_queries=4):
        if type(profiles) is not dict or not 1 <= len(profiles) <= 256:
            raise ValueError("Supply 1 to 256 named rules")
        costs0 = None
        intern = {}
        size = 0
        rows = []
        for name, row in profiles.items():
            _name(name)
            if type(row) is not dict or not 1 <= len(row) <= 2048:
                raise ValueError("Supply 1 to 2048 questions per rule")
            if costs0 is None:
                if len(profiles) * len(row) > 200000:
                    raise ValueError("The table exceeds 200000 cells")
                if costs is None:
                    costs = {q: 1 for q in row}
                if type(costs) is not dict or costs.keys() != row.keys():
                    raise ValueError("Provide one cost per question")
                costs0 = {
                    _name(q): _bounded(costs[q], 1, 10**9, "cost")
                    for q in sorted(map(_name, row))
                }
            if row.keys() != costs0.keys():
                raise ValueError("Every rule must predict the same set of questions")
            values = {}
            for key, pred in row.items():
                text = _pack(pred)
                size += len(text)
                if size > 16_000_000:
                    raise ValueError("Table exceeds 16 million encoded characters")
                values[key] = intern.setdefault(text, text)
            rows.append((name, MappingProxyType(values)))
        self._table = _Table(tuple(rows), MappingProxyType(costs0), None, None)
        self._budget = _bounded(budget, 0, 10**12, "budget")
        self._limit = _bounded(max_queries, 0, 128, "max_queries")
        self._history = ()
        self._live = tuple(range(len(rows)))
        self._failure = None

    @classmethod
    def lists(cls, observations, *, max_items=5, budget=12, max_queries=4):
        """Fit a small deterministic list grammar to supplied prior observations."""
        from .list_rules import build

        profiles, costs, probes, sources = build(observations, max_items)
        # Empty intersection is an explicit contradiction, never a default rule.
        obj = cls(
            profiles or {"_empty": {k: None for k in costs}},
            costs=costs,
            budget=budget,
            max_queries=max_queries,
        )
        if not profiles:
            obj._live = ()
        obj._table = _Table(obj._table.profiles, obj._table.costs, probes, sources)
        return obj

    @property
    def survivors(self):
        return tuple(self._table.profiles[i][0] for i in self._live)

    @property
    def spent(self):
        return sum(self._table.costs[key] for key, _, _ in self._history)

    @property
    def remaining(self):
        return self._budget - self.spent

    @property
    def status(self):
        if self._failure:
            return self._failure
        if not self._live:
            return "contradiction"
        if len(self._live) == 1:
            return "identified"
        if self.ask() is not None:
            return "needs_evidence"
        if self._choose(self._live, 10**12) is None:
            return "ambiguous"
        return "budget_exhausted"

    @property
    def rule(self):
        return self.survivors[0] if self.status == "identified" else None

    def candidate(self):
        """Return inspectable Python text only for an identified list rule."""
        return (
            None if not self._table.sources or not self.rule else self._table.sources[self.rule]
        )

    def probe(self, key):
        """Return a fresh copy of a generated list input, or a user-defined query name."""
        if _name(key) not in self._table.costs:
            raise ValueError("Unknown question")
        if self._table.probes is None:
            return key
        return [list(seq) for seq in self._table.probes[key]]

    def predictions(self, key):
        """Return a copy of each remaining hypothesis's prediction for one question."""
        if _name(key) not in self._table.costs:
            raise ValueError("Unknown question")
        return {
            k: json.loads(row[key]) for k, row in (self._table.profiles[i] for i in self._live)
        }

    def _choose(self, live, available):
        best = choice = None
        if len(live) < 2:
            return None
        rows = [self._table.profiles[i][1] for i in live]
        for key, cost in self._table.costs.items():
            if cost > available:
                continue
            groups = Counter(r[key] for r in rows)
            if len(groups) < 2:
                continue
            peak = max(groups.values())
            pairs = (len(live) ** 2 - sum(v * v for v in groups.values())) // 2
            score = (peak != 1, cost, peak, -pairs, key)
            if best is None or score < best:
                best = score
                choice = Question(key, cost, peak, pairs, len(groups))
        return choice

    def ask(self):
        """Least cost full split if affordable, else cheapest informative question."""
        if self._failure or len(self._history) >= self._limit:
            return None
        return self._choose(self._live, self.remaining)

    def affordable(self, units):
        """Select a question within a tighter remaining external allowance."""
        _bounded(units, 0, 10**12, "units")
        if self._failure or len(self._history) >= self._limit:
            return None
        return self._choose(self._live, min(units, self.remaining))

    def contrast(self, first, second):
        """Cheapest affordable question on which two live rules differ, if any."""
        names = self.survivors
        if first == second or first not in names or second not in names:
            raise ValueError("Choose two distinct surviving rules")
        if self._failure or len(self._history) >= self._limit:
            return None
        return self._choose(
            tuple(self._live[names.index(s)] for s in (first, second)), self.remaining
        )

    def _record(self, key, answer, failure=None):
        other = object.__new__(type(self))
        other._table = self._table
        other._budget = self._budget
        other._limit = self._limit
        other._history = self._history + ((key, answer, failure),)
        other._live = (
            self._live
            if failure
            else tuple(i for i in self._live if self._table.profiles[i][1][key] == answer)
        )
        other._failure = failure
        return other

    def observe(self, key, answer):
        """Record one independently obtained answer. A contradiction never picks a winner."""
        if _name(key) not in self._table.costs:
            raise ValueError("Unknown question")
        if any(k == key for k, _, _ in self._history):
            raise ValueError("Question already answered")
        if (
            self._failure
            or not self._live
            or len(self._history) >= self._limit
            or self._table.costs[key] > self.remaining
        ):
            raise ValueError("Investigation stopped or budget exceeded")
        return self._record(key, _pack(answer))

    def run(self, read: Callable):
        """Read only selected inputs. Charge failed attempts. No automatic retry."""
        if not callable(read):
            raise TypeError("Supply a trusted observation function")
        current = self
        while (q := current.ask()) is not None:
            try:
                reply = read(current.probe(q.key))
            except Exception:
                return current._record(q.key, None, "reader_error")
            try:
                current = current.observe(q.key, reply)
            except ValueError:
                return current._record(q.key, None, "invalid_answer")
        return current

    def teaching_pair(self, key, first, second, *, pair, prompts, replies):
        """Format two caller-checked replies for Evolve. No queries or approval here."""
        _name(pair)
        for values in (prompts, replies):
            if type(values) not in (tuple, list) or len(values) != 2:
                raise ValueError("Provide exactly two prompts and independent replies")
        if (
            any(type(p) is not str or not p.strip() or len(p) > 8192 for p in prompts)
            or prompts[0].strip() == prompts[1].strip()
        ):
            raise ValueError("Distinct, nonempty prompts required")
        if any(r not in self.survivors for r in (first, second)) or self._failure:
            raise ValueError("Use surviving rules from a valid investigation")
        predictions = self.predictions(key)
        labels = [_pack(value) for value in replies]
        if labels[0] == labels[1] or labels != [_pack(predictions[r]) for r in (first, second)]:
            raise ValueError(
                "Both independently supplied replies must agree with distinct predictions"
            )
        return [dict(prompt=p, answer=y, pair=pair) for p, y in zip(prompts, labels)]

    def report(self):
        """A local, JSON-ready decision record. It may contain private observations."""
        trace = []
        for key, answer, err in self._history:
            item = dict(question=key, probe=self.probe(key), cost=self._table.costs[key])
            if err:
                item["failure"] = err
            else:
                item["answer"] = json.loads(answer)
            trace.append(item)
        return dict(
            status=self.status,
            rule=self.rule,
            survivors=list(self.survivors),
            spent=self.spent,
            budget=self._budget,
            max_queries=self._limit,
            trace=trace,
        )
