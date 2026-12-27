"""Verified consolidation for one shared binary Evolve receiver."""

from __future__ import annotations
import json, os
from pathlib import Path
from copy import deepcopy
from time import perf_counter
import numpy as np
from .engram import DynamicEngram, _rows
from .engram_memory import rank
from .job import _key
from .consolidation_backend import Reader, combine
from .relational_gate import Expert, Route, promote


class AdaptiveConsolidation:
    """Use checked lessons to learn when to combine a direct Engram and rank-eight LoRA.

    Use one session per worker. History contains raw examples, including verified
    lessons where deployment was vetoed. Never treat check panels as final tests.
    """

    def __init__(
        self,
        model,
        *,
        labels=("A", "B"),
        backend="auto",
        device="auto",
        strategy="adaptive",
        steps=24,
        seed=630,
        max_weight_gb=4,
    ):
        if strategy not in ("adaptive", "memory", "lora", "average", "global", "local"):
            raise ValueError("Unknown consolidation strategy")
        self._strategy = strategy
        if type(steps) is not int or not 3 <= steps <= 96:
            raise ValueError("Use 3 to 96 steps per branch")
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("Invalid seed")
        self._r = DynamicEngram(
            model,
            labels=labels,
            backend=backend,
            device=device,
            site="direct",
            max_weight_gb=max_weight_gb,
        )
        try:
            self._reader = Reader(self._r)
            self._binding = dict(
                self._r._binding, schema="origami.arc/1", steps=steps, seed=seed
            )
            if strategy != "adaptive":
                self._binding["strategy"] = strategy
            self._modes = (strategy,)
            self._reset()
        except BaseException:
            self._r.close()
            raise

    def _reset(self):
        self._events = []
        self._experts = []
        self._routes = {k: [] for k in self._modes}
        self._train = self._cal = self._guard = None
        self._seen = set()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._reset()
        self._reader = None
        self._r.close()

    def _open(self):
        if self._reader is None:
            raise RuntimeError("Closed consolidation session")

    @property
    def version(self):
        return len(self._events)

    @property
    def labels(self):
        return self._r.labels

    def _logits(self, b, weights):
        if weights is None:
            return np.zeros(len(b.view))
        return self._reader.predict(b, weights)

    def _outputs(self, b, indices):
        return {
            i: self._experts[i].output(
                b.view, self._logits(b, self._experts[i].weights)
            )
            for i in sorted(indices)
        }

    def _decision(self, k, b, results, path=None):
        z = np.tanh(self._r._logits(b.view.last))
        origin = np.zeros(len(z), int)
        fraction = np.zeros(len(z))
        for route in self._routes[k] if path is None else path:
            z, w, updated = route.mix(results[route.index], z)
            fraction = np.where(updated, w, fraction)
            origin = np.where(updated, route.index + 1, origin)
        return z, origin, fraction

    def _path(self, version):
        if version is None:
            return self._routes[self._strategy]
        if type(version) is not int or not 0 <= version <= self.version:
            raise ValueError(
                "Use a retained lesson version or zero for the frozen base"
            )
        path = []
        for event in self._events[:version]:
            if event["decision"] is not None:
                r = Route(**event["decision"])
                if r.threshold is None:
                    path = []
                path.append(r)
        return path

    def predict(self, prompts, *, trace=False, version=None):
        """Return two-token decisions. Scores are calibrated decision margins, not probabilities."""
        self._open()
        path = self._path(version)
        b = self._reader.encode(prompts)
        outputs = {}
        for r in path:
            i = r.index
            expert = self._experts[i]
            # Membership uses the frozen features even on a LoRA-only branch.
            z = (
                np.zeros(len(b.view))
                if r.choice == "memory"
                else self._reader.predict(b, expert.weights)
            )
            outputs[i] = expert.output(b.view, z)
        z, origin, w = self._decision(self._strategy, b, outputs, path)
        answers = [self.labels[int(v < 0)] for v in z]
        if not trace:
            return answers
        name = {0: "base", **{r.index + 1: r.choice for r in path}}
        return dict(
            answers=answers,
            margin=z.tolist(),
            version=self.version if version is None else version,
            branch=origin.tolist(),
            route=[name[int(v)] for v in origin],
            memory_share=w.tolist(),
        )

    def _validate(self, lesson, verify):
        if not callable(verify):
            raise ValueError("Provide a verifier")
        if self.version >= 8:
            raise ValueError("Eight lessons per session")
        seen = self._seen.copy()
        for role in ("teach", "calibrate", "checks"):
            rows = _rows(lesson[role])
            if len(rows) > 48:
                raise ValueError("Use up to 24 pairs per split")
            self._r._tokens(rows, seen)
            for i, p in enumerate(rows):
                if (
                    verify(p, self.labels[i % 2]) is not True
                    or verify(p, self.labels[1 - i % 2]) is not False
                ):
                    raise ValueError("Ambiguous or unverified answer")
        return seen

    def teach(self, pairs, *, calibrate, checks, verify):
        """Check, fit, compare and record. A veto preserves serving but keeps checked evidence."""
        self._open()
        start = perf_counter()
        lesson = deepcopy(dict(teach=pairs, calibrate=calibrate, checks=checks))
        seen = self._validate(lesson, verify)
        reader = self._reader
        index = self.version
        train = combine(self._train, reader.encode(_rows(lesson["teach"])))
        cal = combine(self._cal, reader.encode(_rows(lesson["calibrate"])))
        guard = combine(self._guard, reader.encode(_rows(lesson["checks"])))
        if self._strategy == "memory":
            train.prefix = cal.prefix = guard.prefix = None

        def old(b):
            return 0 if b is None else len(b.view)

        ready = perf_counter()
        seed = self._binding["seed"] + index
        best = None
        attempts = []
        branches = (
            () if self._strategy == "memory" else ((0.002, False), (0.0007, index > 0))
        )
        for lr, warm in branches:
            init = self._experts[-1].weights if warm else reader.state()
            for p, z, event in reader.fit(
                train, cal, init, seed, lr, self._binding["steps"]
            ):
                score = rank(z, 0)
                attempts.append(
                    dict(event, warm=warm, score=score, elapsed=perf_counter() - start)
                )
                if best is None or score > best[0]:
                    best = (score, p, z, len(attempts) - 1)
        if branches:
            _, p, z, selected = best
        else:
            p, z, selected = None, np.zeros(len(cal.view)), None
        trained = perf_counter()
        trial = Expert(
            train.view, cal.view, z, p, old(self._train), old(self._cal), seed
        )
        prepared = perf_counter()
        indices = {route.index for path in self._routes.values() for route in path}
        outputs = self._outputs(guard, indices)
        out = trial.output(guard.view, self._logits(guard, p))
        evaluated = perf_counter()
        proposed = {}
        reports = {}
        for policy in self._modes:
            prior, _, _ = self._decision(policy, guard, outputs)
            mode = policy.removesuffix("_plain")
            thresholds = [None] if policy.endswith("_plain") else trial.thresholds
            route, after, events = promote(
                index, mode, thresholds, out, prior, old(self._guard)
            )
            path = self._routes[policy]
            if route:
                path = [route] if route.threshold is None else [*path, route]
            proposed[policy] = path
            reports[policy] = dict(
                action=route.record() if route else None,
                checks=events,
                prior=prior.tolist(),
                after=after.tolist(),
                path=[a.record() for a in path],
            )
        final = reports[self._strategy]
        record = dict(
            lesson=lesson, decision=deepcopy(final["action"]), selected=selected
        )
        self._events.append(record)
        self._experts.append(trial)
        self._train, self._cal, self._guard = train, cal, guard
        self._seen, self._routes = seen, proposed
        end = perf_counter()
        action = final["action"]
        report = dict(
            version=self.version,
            action=action["choice"] if action else "preserve",
            threshold=action["threshold"] if action else None,
            retained=len(proposed[self._strategy]),
            global_share=trial.w if branches else None,
            attempts=attempts,
            selected=selected,
            checks=final["checks"],
            seconds=end - start,
            costs=dict(
                encode=ready - start,
                train=trained - ready,
                fit_gate=prepared - trained,
                evaluate=evaluated - prepared,
                select=end - evaluated,
            ),
        )
        if len(self._modes) > 1:
            report["policies"] = reports
        return report

    def _replay(self, records, verify):
        self._open()
        if not callable(verify):
            raise ValueError("Supply an independent checker")
        old = self.__dict__.copy()
        self._reset()
        try:
            for rec in records:
                l = rec["lesson"]
                self.teach(
                    l["teach"],
                    calibrate=l["calibrate"],
                    checks=l["checks"],
                    verify=verify,
                )
                if _key(self._events[-1]) != _key(rec):
                    raise ValueError("Changed decision during replay")
        except BaseException:
            self.__dict__.update(old)
            raise
        return self.version

    def rollback(self, *, verify):
        """Undo the latest lesson, including evidence retained after a veto."""
        if self.version == 0:
            raise ValueError("Nothing to roll back")
        return self._replay(self._events[:-1], verify)

    def save(self, path):
        """Private, replayable history. Contains raw prompts. Rebuilding retrains the adapters."""
        self._open()
        data = dict(binding=self._binding, events=self._events)
        blob = json.dumps(
            dict(data=data, digest=_key(data)), ensure_ascii=False
        ).encode()
        if len(blob) > 16 * 1024**2:
            raise ValueError("Replay too large")
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
        ) as f:
            f.write(blob)
        return Path(path)

    def restore(self, path, *, verify):
        """Refit the whole trusted log on a fresh identical receiver and recheck choices."""
        if self.version:
            raise ValueError("Use a fresh session")
        with Path(path).open("rb") as f:
            blob = f.read(16 * 1024**2 + 1)
        if len(blob) > 16 * 1024**2:
            raise ValueError("Replay too large")
        obj = json.loads(blob)
        data = obj["data"]
        if (
            data["binding"] != self._binding
            or _key(data) != obj["digest"]
            or not isinstance(data["events"], list)
            or len(data["events"]) > 8
        ):
            raise ValueError("Record changed or incompatible")
        return self._replay(data["events"], verify)
