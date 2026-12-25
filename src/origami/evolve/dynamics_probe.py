"""Resolve new expressions by asking an external checker about their effects."""

from copy import deepcopy
from itertools import product
import numpy as np
from .dynamics import DynamicsReceiver, _matrix, _label
from .discovery import _seal, _name


def _tests(receiver):
    prg = receiver.report["program"]
    op = {s: np.array(a, dtype=np.int64) for s, a in prg["operators"].items()}
    library = np.array([_matrix(i) for i in range(72)], dtype=np.int64)

    def transform(w):
        a = np.eye(3, dtype=np.int64)
        for i in w:
            a = op[i] @ a
        return a

    contexts = []
    bits = []
    for n in range(5):
        for w in product(receiver.symbols, repeat=n):
            for i in range(n + 1):
                p, q = w[:i], w[i:]
                contexts.append((p, q))
                if prg["direction"] == "reverse":
                    p, q = q[::-1], p[::-1]
                bits.append((transform(q) @ library @ transform(p))[:, 0, 2] > 0)
    keys = {
        int(np.flatnonzero(np.all(library == m, axis=(1, 2)))[0]): s
        for s, m in op.items()
    }
    if len(keys) != len(op):
        raise ValueError("The program contains identical commands")
    return contexts, np.array(bits, dtype=bool), keys


def _resolve(tests, p, probe, limit):
    contexts, bits, keys = tests
    available = np.ones(len(contexts), bool)
    transcript = []
    winners = []

    def finish(reason):
        return dict(
            command=keys[winners[0]] if reason == "verified" else None,
            reason=reason,
            observations=transcript,
        )

    for phase in ("identify", "confirm"):
        remaining = np.arange(bits.shape[1])
        while len(remaining) > 1:
            if len(transcript) >= limit:
                return finish("budget")
            count = bits[:, remaining].sum(1)
            merit = np.where(available, np.minimum(count, len(remaining) - count), -1)
            i = int(np.argmax(merit))
            if merit[i] <= 0:
                return finish("unresolved")
            a, b = contexts[i]
            bit = _label(probe(a, p, b))
            available[i] = False
            transcript.append(dict(stage=phase, before=list(a), after=list(b), y=bit))
            remaining = remaining[bits[i, remaining] == bit]
        if int(remaining[0]) not in keys:
            return finish("unlisted")
        winners.append(int(remaining[0]))
    return finish("verified" if winners[0] == winners[1] else "disagreement")


class ProbedCommands:
    """Only aliases verified twice are usable. No unchecked command ever executes."""

    def __init__(self, receiver, report):
        self._receiver = receiver
        self._report = deepcopy(report)
        self._stamp = _seal(self._report)

    @property
    def report(self):
        return deepcopy(self._report)

    def verify(self):
        self._receiver.verify()
        if self._stamp != _seal(self._report):
            raise ValueError("Changed probe record")
        return True

    def predict(self, steps, *, trace=False):
        self.verify()
        if (
            not isinstance(steps, (tuple, list))
            or len(steps) > 256
            or not all(map(_name, steps))
        ):
            raise ValueError("Supply a list of up to 256 steps")
        aliases = self._report["expressions"]
        commands = [
            p if p in self._receiver.symbols else aliases.get(p, {}).get("command")
            for p in steps
        ]
        if None in commands:
            return dict(commands=commands, answer=None, coordinate=None, states=None)
        return dict(commands=commands, **self._receiver.predict(commands, trace=trace))


def resolve_commands(receiver, phrases, *, probe, budget):
    """Spend at most budget binary checks in total. Repeated expressions are free."""
    if (
        not isinstance(receiver, DynamicsReceiver)
        or not receiver.verify()
        or not receiver.accepted
    ):
        raise ValueError("Require a verified program")
    if (
        not isinstance(phrases, (tuple, list))
        or not 1 <= len(phrases) <= 256
        or not all(map(_name, phrases))
    ):
        raise ValueError("Supply 1–256 short phrases")
    if not callable(probe) or type(budget) is not int or not 0 <= budget <= 8192:
        raise ValueError("Use a callable and an explicit budget of 0–8192 checks")
    tests = _tests(receiver)
    records = {}
    count = 0
    for p in dict.fromkeys(phrases):
        if p in receiver.symbols:
            continue
        r = _resolve(tests, p, probe, min(32, budget - count))
        records[p] = r
        count += len(r["observations"])
    return ProbedCommands(
        receiver,
        dict(
            schema="origami.probed_commands/1",
            budget=budget,
            checks=count,
            expressions=records,
        ),
    )
