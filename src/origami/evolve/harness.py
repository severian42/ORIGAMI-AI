"""Bounded strategy discovery with trusted local callbacks and independent confirmation.

The editor proposes text. Only the host can interpret that text, execute inference
or provide a verdict. Neither labels nor confirmation rows go into editor requests.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


def _text(value, limit):
    if (
        type(value) is not str
        or not value.strip()
        or len(value) > limit
        or "\x00" in value
    ):
        raise ValueError("Expected bounded nonempty text")
    return value


def _number(value, limit):
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"Expected integer from 1 to {limit}")
    return value


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Trial:
    """One aligned run. Verification is per example, never model agreement."""

    strategy: str
    answers: tuple[str, ...]
    correct: tuple[bool, ...]

    @property
    def score(self):
        return sum(self.correct)


@dataclass(frozen=True)
class Review:
    """An editor sees practice results only. The first trial is the incumbent."""

    role: str
    inputs: tuple[str, ...]
    trials: tuple[Trial, ...]
    library: tuple[str, ...]


@dataclass(frozen=True)
class Discovery:
    trials: tuple[Trial, ...]
    selected: int
    confirmation: tuple[Trial, ...]
    adopted: bool
    strategy: str


@dataclass(frozen=True)
class Lesson:
    key: str
    prompt: str
    answer: str
    rescued: bool

    def training_row(self):
        """Standard Evolve teaching row. Include neither the tip nor the case ID."""
        return {"prompt": self.prompt, "answer": self.answer}


@dataclass(frozen=True)
class Transfer:
    """Behavioral evidence on supplied cases only. Never authorizes deployment."""

    total: int
    plain: int
    assisted: int
    cold: int
    assisted_fixes: tuple[str, ...]
    recovered: tuple[str, ...]
    new_losses: tuple[str, ...]
    protected_correct: int
    forgotten: tuple[str, ...]

    @property
    def passed(self):
        return (
            self.assisted > self.plain
            and self.cold > self.plain
            and bool(self.recovered)
            and self.protected_correct > 0
            and not self.forgotten
        )


def _panel(rows):
    if type(rows) is not dict or not 1 <= len(rows) <= 4096:
        raise ValueError("Supply 1 to 4096 cases as an ID to prompt dictionary")
    return tuple((_text(k, 256), _text(v, 16384)) for k, v in rows.items())


def _signatures(items):
    return [
        key
        for k, v in items
        for key in (
            _digest("id:" + k),
            _digest("text:" + " ".join(v.split()).casefold()),
        )
    ]


class Harness:
    """One sequential investigation scope. Supply solve(prompts, tip), verify(id, answer)."""

    def __init__(self, *, scope: str, budget: int = 2048, rounds: int = 3):
        self._scope = _text(scope, 256)
        self._budget = _number(budget, 100000)
        self._rounds = _number(rounds, 32)
        self._spent = self._edits = self._attempts = 0
        self._library = ()
        self._sealed = False
        self._seen = set()
        self._busy = False

    @property
    def strategy(self):
        return self._library[-1] if self._library else ""

    @property
    def library(self):
        return self._library

    @property
    def usage(self):
        return dict(
            cases_reserved=self._spent, edits=self._edits, rounds=self._attempts
        )

    def _reserve(self, items, cost):
        if self._sealed:
            raise RuntimeError("This investigation has entered its final audit")
        if self._busy:
            raise RuntimeError("Nested operations are not supported")
        marks = _signatures(items)
        if len(set(marks)) != len(marks) or self._seen.intersection(marks):
            raise ValueError("Repeated case ID or normalized prompt")
        if self._spent + cost > self._budget:
            raise ValueError("Harness case budget exceeded")
        self._spent += cost
        self._seen.update(marks)
        self._busy = True

    @staticmethod
    def _run(items, tip, solve, verify):
        prompts = tuple(v for _, v in items)
        answers = solve(prompts, tip)
        if type(answers) not in (tuple, list) or len(answers) != len(items):
            raise ValueError("Expected one answer per input, in order")
        answers = tuple(_text(x, 16384) for x in answers)
        verdicts = tuple(verify(k, a) for (k, _), a in zip(items, answers))
        if any(type(v) is not bool for v in verdicts):
            raise ValueError("Verifier must return a bool per case")
        return Trial(tip, answers, verdicts)

    def discover(
        self,
        practice,
        confirm,
        *,
        solve: Callable,
        edit: Callable,
        verify: Callable,
        min_gain: int = 1,
    ):
        """Compare two scoped proposals, then a composition. Confirm only one winner.

        Each call consumes one round, up to three edits and reserves worst-case
        solver work even when an editor declines, raises or returns a duplicate.
        """
        a, b = _panel(practice), _panel(confirm)
        _number(min_gain, min(len(a), len(b)))
        if self._attempts >= self._rounds:
            raise ValueError("No discovery rounds remaining")
        self._reserve(a + b, 4 * len(a) + 2 * len(b))
        self._attempts += 1
        try:
            trials = [self._run(a, self.strategy, solve, verify)]
            for role in ("general", "domain", "compose"):
                self._edits += 1
                visible = trials if role == "compose" else trials[:1]
                tip = edit(
                    Review(role, tuple(v for _, v in a), tuple(visible), self.library)
                )
                if tip is None:
                    continue
                tip = _text(tip, 2048).strip()
                if all(tip != t.strategy for t in trials):
                    trials.append(self._run(a, tip, solve, verify))
            best = max(range(len(trials)), key=lambda i: trials[i].score)
            checks = ()
            adopted = False
            if trials[best].score >= trials[0].score + min_gain:
                checks = tuple(
                    self._run(b, t.strategy, solve, verify)
                    for t in (trials[0], trials[best])
                )
                adopted = checks[1].score >= checks[0].score + min_gain
                if adopted:
                    self._library += (trials[best].strategy,)
            return Discovery(tuple(trials), best, checks, adopted, self.strategy)
        finally:
            self._busy = False

    def lessons(self, rows, *, solve: Callable, verify: Callable):
        """Extract verified, unassisted training pairs. Never substitute a failed answer."""
        if not self.strategy:
            raise ValueError("No confirmed strategy")
        items = _panel(rows)
        self._reserve(items, 2 * len(items))
        try:
            plain = self._run(items, "", solve, verify)
            guided = self._run(items, self.strategy, solve, verify)
            return tuple(
                Lesson(k, p, guided.answers[i], not plain.correct[i])
                for i, (k, p) in enumerate(items)
                if guided.correct[i]
            )
        finally:
            self._busy = False

    def audit(self, cases, protected, *, plain, assisted, cold, verify):
        """Seal and grade precomputed predictions. The host must isolate the cold run.

        Cases, protected and all three prediction sheets are ID-keyed dictionaries.
        Only the plain and cold sheets include protected prompts. Freeze ALL sheets
        before calling the verifier. No model calls or usage charges in this method.
        """
        if not self.strategy:
            raise ValueError("No confirmed strategy")
        new, old = _panel(cases), _panel(protected)
        marks = _signatures(new + old)
        if self._busy or self._sealed:
            raise RuntimeError("Busy or already audited")
        if len(set(marks)) != len(marks) or self._seen.intersection(marks):
            raise ValueError("Reused audit case ID or prompt")
        ids = tuple(k for k, _ in new)
        previous = tuple(k for k, _ in old)

        def freeze(sheet, expected):
            if type(sheet) is not dict or sheet.keys() != set(expected):
                raise ValueError("Prediction IDs must match the complete panel")
            return {k: _text(sheet[k], 16384) for k in expected}

        before = freeze(plain, ids + previous)
        helped = freeze(assisted, ids)
        after = freeze(cold, ids + previous)
        self._sealed = True

        def grade(sheet):
            correct = set()
            for key, answer in sheet.items():
                ok = verify(key, answer)
                if type(ok) is not bool:
                    raise ValueError("Verifier must return a bool per case")
                if ok:
                    correct.add(key)
            return correct

        a, b, c = grade(before), grade(helped), grade(after)
        fixes = b - a
        return Transfer(
            len(new),
            len(a.intersection(ids)),
            len(b),
            len(c.intersection(ids)),
            tuple(sorted(fixes)),
            tuple(sorted(fixes & c)),
            tuple(sorted((a - c).intersection(ids))),
            len(a.intersection(previous)),
            tuple(sorted((a - c).intersection(previous))),
        )

    def save(self, path):
        """Save once to a trusted private path. Snapshots are not authentication."""
        if self._busy:
            raise RuntimeError("Cannot save in a callback")
        state = dict(
            schema=1,
            sealed=self._sealed,
            scope=self._scope,
            budget=self._budget,
            rounds=self._rounds,
            usage=self.usage,
            library=self._library,
            seen=sorted(self._seen),
        )
        payload = json.dumps(state, sort_keys=True)
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump([payload, _digest(payload)], f)

    @classmethod
    def load(cls, path, *, scope):
        """Reopen a trusted snapshot for the same model, task and checker."""
        with Path(path).open("rb") as f:
            data = f.read(20_000_001)
        if len(data) > 20_000_000:
            raise ValueError("Oversized strategy snapshot")
        payload, stamp = json.loads(data)
        if type(payload) is not str or _digest(payload) != stamp:
            raise ValueError("Corrupt strategy snapshot")
        s = json.loads(payload)
        if s["schema"] != 1 or s["scope"] != scope:
            raise ValueError("Wrong strategy scope or version")
        obj = cls(scope=scope, budget=s["budget"], rounds=s["rounds"])
        obj._sealed = s.get("sealed", False)
        if type(obj._sealed) is not bool:
            raise ValueError("Invalid audit state")
        u = s["usage"]
        obj._spent = u["cases_reserved"]
        obj._edits = u["edits"]
        obj._attempts = u["rounds"]
        for n, bound in (
            (obj._spent, obj._budget),
            (obj._attempts, obj._rounds),
            (obj._edits, 3 * obj._attempts),
        ):
            if type(n) is not int or not 0 <= n <= bound:
                raise ValueError("Invalid strategy usage")
        obj._library = tuple(_text(t, 2048) for t in s["library"])
        obj._seen = set(s["seen"])
        if (
            len(obj.library) > obj._attempts
            or len(obj._seen) > obj._spent
            or any(type(v) is not str or len(v) != 64 for v in obj._seen)
        ):
            raise ValueError("Invalid strategy history")
        return obj
