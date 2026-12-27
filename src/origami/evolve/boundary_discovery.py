"""A versioned change-of-decision receiver built on Dynamic Engram."""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import json, os
import numpy as np
from .engram import DynamicEngram, _rows
from .engram_memory import Memory
from .boundary_rules import Change, learn
from .job import _key


class BoundaryDiscovery:
    """Discover binary policy changes from checked before/after cases.

    Inputs are paired renderings of the same situation. A trustworthy reviewer
    supplies the two policy outcomes, never the type or scope of the change.
    """

    def __init__(
        self,
        model,
        *,
        labels=("A", "B"),
        backend="auto",
        device="auto",
        max_weight_gb=4,
        feature_order="short",
    ):
        if feature_order not in ("short", "mixed"):
            raise ValueError("Use short or mixed feature order")
        self._feature_order = feature_order
        self._r = DynamicEngram(
            model,
            labels=labels,
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
            site="direct",
        )
        self._binding = dict(self._r._binding, schema="origami.boundary/1")
        if feature_order == "mixed":
            self._binding["feature_order"] = feature_order
        self._reset()

    def _reset(self):
        self._base = None
        self._source = None
        self._seen = set()
        self._events = []
        self._changes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._reset()
        self._r.close()

    @property
    def version(self):
        return len(self._events)

    @property
    def labels(self):
        return self._r.labels

    def fit(self, pairs, *, verify):
        """Fit an initial frozen-feature memory in first/second label order."""
        if self._base is not None:
            raise ValueError("Use a fresh session")
        pairs = deepcopy(pairs)
        rows = _rows(pairs)
        if not callable(verify):
            raise ValueError("Provide a verifier")
        seen = set()
        tokens = self._r._tokens(rows, seen)
        for i, s in enumerate(rows):
            if (
                verify(s, self.labels[i % 2]) is not True
                or verify(s, self.labels[1 - i % 2]) is not False
            ):
                raise ValueError("Unverified source")
        self._base = Memory(self._r._view(rows, tokens), "joint")
        self._source = pairs
        self._seen = seen
        return self

    def _require(self):
        if self._base is None:
            raise RuntimeError("Fit or restore the source first")

    def _prepare(self, pool, checks):
        self._require()
        if self.version >= 8:
            raise ValueError("Eight revisions per session")
        _rows(pool)
        _rows(checks)
        if not 8 <= len(pool) <= 128 or not 2 <= len(checks) <= 64:
            raise ValueError("Use 8–128 probes and 2–64 independent checks")
        seen = self._seen.copy()
        # A case may retain exactly the same surface form in both environments.
        # Separate cases and earlier splits must still be disjoint.
        before, after = map(list, zip(*pool))
        for rows in (pool, checks):
            for a, b in rows:
                original = seen.copy()
                self._r._tokens([a], seen)
                self._r._tokens([b], original)
                seen.update(original)
        features = self._r._view(before + after)
        guard = [p[1] for p in checks]
        return before, after, features, guard, self._r._view(guard), seen

    def _checked(self, review, pair):
        v = review(*pair)
        if (
            not isinstance(v, (list, tuple))
            or len(v) != 2
            or any(not isinstance(a, str) or a not in self.labels for a in v)
        ):
            raise ValueError("Reviewer must return both verified labels")
        return tuple(self.labels.index(a) for a in v)

    def _base_labels(self, view):
        return (self._base.evidence(view)[0] < 0).astype(np.int8)

    def _decision(self, requests, view, changes):
        labels = self._base_labels(view)
        masks = []
        for c in changes:
            m = c.apply(requests, view)
            labels ^= m
            masks.append(m)
        return labels, masks

    def predict(self, prompts, *, trace=False, version=None):
        self._require()
        v = self.version if version is None else version
        if type(v) is not int or not 0 <= v <= self.version:
            raise ValueError("Invalid version")
        view = self._r._view(prompts)
        z, masks = self._decision(prompts, view, self._changes[:v])
        answers = [self.labels[t] for t in z]
        if not trace:
            return answers
        return dict(
            answers=answers,
            version=v,
            source=[self.labels[t] for t in self._base_labels(view)],
            applied=[
                [j + 1 for j, m in enumerate(masks) if m[i]] for i in range(len(z))
            ],
        )

    def _propose(
        self,
        prepared,
        pool,
        checks,
        review,
        budget,
        method,
        changes,
        forced=None,
        feature_order=None,
    ):
        old, new, features, guard, gv, _ = prepared
        asked = []

        def probe(i):
            a, b = self._checked(review, pool[i])
            asked.append((i, a, b))
            return bool(a != b)

        trial, report = learn(
            old,
            new,
            features,
            probe,
            budget,
            method,
            forced,
            feature_order or self._feature_order,
        )
        if forced is not None:
            for i, y in zip(*forced):
                if probe(int(i)) != y:
                    raise ValueError("Changed reviewer verdict")
        truth = np.array([self._checked(review, row) for row in checks], dtype=np.int8)
        flips = truth[:, 0] != truth[:, 1]
        apply = trial.apply(guard, gv)
        prior, _ = self._decision(guard, gv, changes)
        outcome = prior ^ apply
        lost = int(((prior == truth[:, 1]) & (outcome != truth[:, 1])).sum())
        false = int((apply & ~flips).sum())
        gain = int((outcome == truth[:, 1]).sum() - (prior == truth[:, 1]).sum())
        accepted = report["kind"] in ("rule", "exception") and false == 0 and gain > 0
        # No regression is permitted on any unchanged check. On actual reversals
        # measure gain against the new policy (a previously wrong guess can match it).
        if accepted:
            action = "commit"
        elif report["kind"] == "wording" and not flips.any():
            action = "preserve"
        else:
            action = "review"
        report.update(
            action=action,
            gain=gain,
            affected=int(flips.sum()),
            false_changes=false,
            lost_vs_new=lost,
            probe_count=len(asked),
            check_count=len(checks),
            verdicts=_key([asked, truth.tolist()]),
        )
        return (trial if accepted else Change("preserve")), report, trial

    def update(self, cases, *, checks, review, budget=16):
        """Ask at most budget discovery questions plus the specified independent checks."""
        start = perf_counter()
        if not callable(review):
            raise ValueError("Provide a paired reviewer")
        cases, checks = deepcopy(cases), deepcopy(checks)
        _rows(cases)
        if type(budget) is not int or not 1 <= budget <= len(cases):
            raise ValueError("Choose a valid review budget")
        prepared = self._prepare(cases, checks)
        accepted, report, _ = self._propose(
            prepared, cases, checks, review, budget, "adaptive", self._changes
        )
        self._changes.append(accepted)
        self._events.append(
            dict(cases=cases, checks=checks, budget=budget, decision=deepcopy(report))
        )
        self._seen = prepared[-1]
        return dict(report, seconds=perf_counter() - start, version=self.version)

    def rollback(self):
        """Remove the latest review including a veto. Existing saved files are unchanged."""
        if not self.version:
            raise ValueError("No revision")
        seen = set()
        self._r._tokens(_rows(self._source), seen)
        for event in self._events[:-1]:
            for a, b in (*event["cases"], *event["checks"]):
                for s in (a, b):
                    keys = set()
                    self._r._tokens([s], keys)
                    seen.update(keys)
        self._seen = seen
        self._events.pop()
        self._changes.pop()
        return self.version

    def save(self, path):
        """Exclusive private replay log containing raw texts and decisions."""
        self._require()
        data = dict(binding=self._binding, source=self._source, events=self._events)
        blob = json.dumps(
            dict(data=data, digest=_key(data)), ensure_ascii=False
        ).encode()
        if len(blob) > 32 * 1024**2:
            raise ValueError("Replay too large")
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
        ) as f:
            f.write(blob)
        return Path(path)

    def restore(self, path, *, verify, review):
        if self._base is not None:
            raise ValueError("Use a fresh session")
        with Path(path).open("rb") as f:
            blob = f.read(32 * 1024**2 + 1)
        if len(blob) > 32 * 1024**2:
            raise ValueError("Replay too large")
        obj = json.loads(blob)
        data = obj["data"]
        if (
            data["binding"] != self._binding
            or _key(data) != obj["digest"]
            or not isinstance(data["events"], list)
            or len(data["events"]) > 8
        ):
            raise ValueError("Invalid replay")
        try:
            self.fit(data["source"], verify=verify)
            for e in data["events"]:
                self.update(
                    e["cases"], checks=e["checks"], review=review, budget=e["budget"]
                )
                if _key(e) != _key(self._events[-1]):
                    raise ValueError("Changed verdict or decision")
        except BaseException:
            self._reset()
            raise
        return self

    def explain(self, version=None):
        """Inspect the active condition and reviewed neighbor comparisons for a revision."""
        self._require()
        v = self.version if version is None else version
        if type(v) is not int or not 1 <= v <= self.version:
            raise ValueError("Select a reviewed revision")
        event = self._events[v - 1]
        change = self._changes[v - 1]
        report = event["decision"]
        observed = dict(zip(report["probes"], report["effects"]))
        # These are observed outcomes on estimated neighbors. They do not
        # establish that both requests refer to the same underlying case.
        comparisons = [
            [index, other, bool(observed[other])]
            for index, flipped in observed.items()
            if flipped
            for other in report["peers"][index]
            if other in observed
        ]
        clauses = [
            [" ".join(phrase) for phrase in terms]
            for terms in change.clauses
            if terms is not None
        ]
        return dict(
            version=v,
            decision=deepcopy(report),
            active=change.method,
            clauses=clauses,
            required_votes=len(clauses) // 2 + 1 if clauses else None,
            reviewed_neighbors=comparisons,
        )
