"""A separate interactive test. It pays for new endpoint checks for test vocabulary."""

from pathlib import Path
import argparse, random, time
import numpy as np
from origami.evolve import resolve_commands
from origami.evolve.dynamics import _programs, _words, _values, _unique, _matrix
from worlds import read, write, sha, SYMBOLS, other
from language import receiver, source
from audit import stats


def replay(root):
    start = time.perf_counter()
    scores = []
    trace = []
    inputs = [read(root / "queries" / f"{i}.json") for i in range(64, 128)]
    for j, trial in enumerate(inputs):
        rng = random.Random(39400 + j)
        schedule = [tuple(r["word"]) for r in inputs[(j + 1) % 64]["active"]["trace"]]
        remain = [s for s in _words(3, 5) if s and s not in schedule]
        schedule.extend(rng.sample(remain, 20 - len(schedule)))
        spec = trial["generator"]

        def bit(word):
            x, y = 0, 0
            for i in word[::-1] if spec["reverse"] else word:
                swap, u, v, a, b = spec["commands"][i]
                if swap:
                    x, y = y, x
                x, y = u * x + a, v * y + b
            return int(x > 0)

        pool = _programs(3)
        for s in schedule:
            pool = pool[(_values(pool, s) > 0) == bit(s)]
        if not len(pool):
            raise ValueError("True generator missing")
        passed = _unique(pool, _words(3, 5))
        scores.append(int(trial["active"]["identified"]) - int(passed))
        trace.append(
            dict(schedule=schedule, identified=bool(passed), remaining=len(pool))
        )
    return dict(
        success=sum(r["identified"] for r in trace),
        delta=stats(scores, np.random.default_rng(3909)),
        traces=trace,
        seconds=time.perf_counter() - start,
    )


def stress(r):
    program = r.report["program"]
    canonical = {s: np.array(a) for s, a in program["operators"].items()}
    stats = {}
    for i in range(72):
        action = np.array(_matrix(i))
        want = next(
            (s for s, a in canonical.items() if np.array_equal(a, action)), None
        )

        def check(error=None):
            calls = []

            def simulator(a, p, b):
                step = a + (p,) + b
                v = np.array([0, 0, 1])
                for s in step[::-1] if program["direction"] == "reverse" else step:
                    v = (action if s == p else canonical[s]) @ v
                answer = int(v[0] > 0) ^ int(error == len(calls))
                calls.append(answer)
                return answer

            got = resolve_commands(r, ["foreign"], probe=simulator, budget=32)
            return got.report["expressions"]["foreign"], len(calls)

        z, n = check()
        if z["command"] != want:
            raise ValueError("Different command")
        if want is not None:
            for k in range(n):
                if check(k)[0]["command"] is not None:
                    raise ValueError("Bad correction accepted")
        stats[str(i)] = dict(
            steps=n, answer=z["command"], reason=z["reason"], flips=n if want else 0
        )
    return stats


def interactive(root):
    r = receiver(root)
    p = source(root, "test")
    labels = read(root / "phrases/test.truth")
    ids = {k: v for k, (_, v) in zip(p, labels)}
    interface = {(g, v): k for k, (g, v) in zip(p, labels)}
    calls = []

    def checker(a, text, b):
        calls.append((a, text, b))
        return other(
            "route",
            [SYMBOLS.index(s) for s in a] + [ids[text]] + [SYMBOLS.index(s) for s in b],
        )

    tests = r.distinctions()

    def minimal(text):
        values = [checker(tuple(t["before"]), text, tuple(t["after"])) for t in tests]
        return next(
            (j for j in range(3) if values == [t["outcomes"][j] for t in tests]), None
        )

    correct = sum(minimal(k) == ids[k] for k in p)
    basic = dict(checks=len(calls), correct=correct)
    calls.clear()
    start = time.perf_counter()
    safe = resolve_commands(r, p, probe=checker, budget=32 * len(p))
    seconds = time.perf_counter() - start
    if len(calls) != safe.report["checks"]:
        raise ValueError("Wrong cost")
    x = read(root / "cases/route/language.json")
    predictions = [
        safe.predict([interface[i // 32, j] for j in w])["answer"]
        for i, w in enumerate(x)
    ]
    ok = np.array(predictions) == read(root / "cases/route/language.truth")
    return dict(
        basic=basic,
        report=safe.report,
        pairs=int(ok.reshape(-1, 2).all(1).sum()),
        answers=predictions,
        seconds=seconds,
        stress=stress(r),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.out, dict(interactive=interactive(a.root), replay=replay(a.root)))
