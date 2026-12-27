"""Offline training stage. No held-out file or family metadata required."""

from pathlib import Path
from time import perf_counter as clock
import re, json, sys, platform
from importlib.metadata import version
import numpy as np
from origami import BoundaryDiscovery
from origami.evolve.engram_memory import cues, Table, solve, targets
from origami.evolve.job import _key
from origami.evolve.boundary_rules import Change

BUDGET = 24
ARMS = (
    "adaptive",
    "tree",
    "kernel",
    "dense",
    "single",
    "passive",
    "scrambled",
    "lexical",
    "text",
    "preserve",
)


class Sparse:
    def __init__(self, view):
        self.t, self.c = Table(view.cues, 0), Table(view.cues, 1)

    def kernels(self, view):
        return (
            None,
            0.35 * self.t.lookup(view.cues) + 0.65 * self.c.lookup(view.cues),
            None,
        )


class Text:
    similarity_factory = Sparse

    def __init__(self, rows):
        self.cues = tuple(cues(s, re.findall(r"\w+", s.casefold())) for s in rows)

    def take(self, indices):
        v = Text([])
        v.cues = tuple(self.cues[i] for i in indices)
        return v


class TextOnly(BoundaryDiscovery):
    """Standalone CPU spelling control, no dependency on inference outputs."""

    def __init__(self, source, verify):
        self._feature_order = "short"
        self._reset()
        rows = [s for pair in source for s in pair]
        if not all(
            verify(s, "AB"[j % 2]) and not verify(s, "AB"[1 - j % 2])
            for j, s in enumerate(rows)
        ):
            raise ValueError("Bad source")
        v = Text(rows)
        self._base = Sparse(v)
        self.alpha = solve(self._base.kernels(v)[1], targets(len(rows)))

    @property
    def labels(self):
        return ("A", "B")

    def _base_labels(self, v):
        return (self._base.kernels(v)[1] @ self.alpha < 0).astype(np.int8)


def split(step):
    p, c = ([r[:2] for r in step[s]] for s in ("pool", "checks"))
    outcomes = {
        (a, b): ("AB"[x], "AB"[y]) for s in ("pool", "checks") for a, b, x, y in step[s]
    }
    if len(outcomes) != len(p) + len(c):
        raise ValueError("Overlapping cases")
    return p, c, lambda a, b: outcomes[a, b]


def source_verifier(source):
    expected = {s: "AB"[j] for pair in source for j, s in enumerate(pair)}
    return lambda s, l: expected[s] == l


def fit_stream(r, tr, arms=ARMS):
    r._reset()
    history = {a: [] for a in arms}
    proposals = {a: [] for a in arms}
    results = []
    cost = {a: 0.0 for a in arms}
    source = tr["source"]
    verify = source_verifier(source)
    start = clock()
    r.fit(source, verify=verify)
    cost["native_fit"] = clock() - start
    start = clock()
    cpu = TextOnly(source, verify)
    cpu._feature_order = r._feature_order
    cost["text_fit"] = clock() - start
    cost["native_views"] = 0.0
    for step in tr["steps"]:
        pool, checks, review = split(step)
        start = clock()
        prep = r._prepare(pool, checks)
        cost["native_views"] += clock() - start
        r._seen = prep[-1]
        record = {}
        for a in arms:
            if a == "preserve":
                history[a].append(Change("preserve"))
                proposals[a].append(Change("preserve"))
                continue
            start = clock()
            batch = prep
            obj = r
            strategy = "adaptive" if a in ("short", "same_queries") else a
            if a == "text":
                obj = cpu
                strategy = "lexical"
                before, after = map(list, zip(*pool))
                guards = [x[1] for x in checks]
                batch = (
                    before,
                    after,
                    Text(before + after),
                    guards,
                    Text(guards),
                    None,
                )
            forced = None
            if a in ("tree", "same_queries", "kernel", "dense", "single", "scrambled"):
                ref = record["adaptive"]
                forced = (np.array(ref["probes"]), np.array(ref["effects"], dtype=bool))
            calls = []

            def reviewer(b, h):
                calls.append((b, h))
                return review(b, h)

            chosen, report, candidate = obj._propose(
                batch,
                pool,
                checks,
                reviewer,
                BUDGET,
                strategy,
                history[a],
                forced,
                "short" if a in ("short", "same_queries") else None,
            )
            if len(set(calls)) != BUDGET + len(checks) or calls != [
                tuple(pool[j]) for j in report["probes"]
            ] + list(map(tuple, checks)):
                raise RuntimeError("Review trace mismatch")
            if forced is not None and report["verdicts"] != ref["verdicts"]:
                raise ValueError("Unmatched probes")
            history[a].append(chosen)
            proposals[a].append(candidate)
            cost[a] += clock() - start
            record[a] = report
        results.append(record)
    return results, cost, cpu, history, proposals


def store(path, report):
    with path.open("x") as f:
        json.dump(dict(report=report, sha256=_key(report)), f, allow_nan=False)


def main(train, model, out):
    data = json.loads(Path(train).read_text())
    if len(data) != 12:
        raise ValueError("Expected 12 independent streams")
    start = clock()
    with BoundaryDiscovery(model, backend="mlx") as r:
        init = clock() - start
        study = dict(
            config=r._binding,
            init=init,
            data=_key(data),
            budget=BUDGET,
            streams=[],
            versions={
                k: version(k) for k in ("mlx", "mlx-lm", "transformers", "numpy")
            },
            python=platform.python_version(),
        )
        for i, tr in enumerate(data):
            s = clock()
            reports, cost, *_ = fit_stream(r, tr)
            study["streams"].append(dict(records=reports, cost=cost))
            print(i, round(clock() - s, 3), flush=True)
        study["total"] = clock() - start
        store(Path(out), study)


if __name__ == "__main__":
    main(*sys.argv[1:])
