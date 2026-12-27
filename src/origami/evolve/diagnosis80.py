"""Small, budgeted decisions about what to observe before one verified repair."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib, json
import numpy as np
from .temporal76 import _id
from .job import _key
from .artifacts import write_once


@dataclass(frozen=True)
class Diagnosis:
    """Proposal from observed evidence only. Support counts distinct teaching groups."""

    repair: str | None
    probes: tuple[str, ...]
    spent: int
    support: int
    reason: str


def _code(v):
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 0 <= v < 32:
        return int(v)
    raise ValueError("Use integer observation codes 0 to 31")


def _unique(values):
    if len({_id(k).casefold() for k in values}) != len(values):
        raise ValueError("Names must be distinct")


class DiagnosisPolicy:
    """Learn a conditional choice of observations from checked counterfactual trials.

    Probe names and positive integer costs and repair prerequisites belong to
    the application. Context and outcomes must be obtained from allowed data.
    """

    def __init__(self, *, receiver, probes, repairs, budget=2):
        if (
            not isinstance(probes, dict)
            or not 1 <= len(probes) <= 8
            or any(type(c) != int or not 1 <= c <= 100 for c in probes.values())
        ):
            raise ValueError("Supply 1 to 8 named probes with integer costs 1 to 100")
        if not isinstance(repairs, dict) or not 1 <= len(repairs) <= 32:
            raise ValueError("Specify 1 to 32 repairs with their required probes")
        if type(budget) != int or not 0 <= budget <= 100:
            raise ValueError("Invalid budget")
        _unique(probes)
        _unique(repairs)
        self._probes = tuple(probes)
        self._cost = tuple(probes.values())
        self._actions = tuple(repairs)
        req = []
        for deps in repairs.values():
            if (
                not isinstance(deps, (list, tuple))
                or not set(deps) <= set(probes)
                or len(set(deps)) != len(deps)
            ):
                raise ValueError("Invalid prerequisites")
            req.append(sum(1 << self._probes.index(p) for p in deps))
        self._needs = tuple(req)
        self._budget = budget
        self._binding = _key(
            [
                "origami.diagnosis/1",
                _id(receiver),
                self._probes,
                self._cost,
                self._actions,
                self._needs,
                budget,
            ]
        )
        self._roots = None

    @property
    def probes(self):
        return self._probes

    @property
    def repairs(self):
        return self._actions

    @property
    def budget(self):
        return self._budget

    def fit(
        self,
        contexts,
        observations,
        success,
        *,
        groups,
        price=0.01,
        min_groups=2,
        mode="adaptive",
        schedule=(),
        minimum=0.0,
    ):
        """Train on verified failures only. Do not use deployment verdicts as observations.

        Adaptive planning evaluates downstream repair utility for up to three
        probes. Greedy uses the immediate utility. Fixed follows a supplied order.
        """
        x = np.asarray(observations)
        y = np.asarray(success)
        n = len(contexts)
        if (
            not 1 <= n <= 65536
            or len(groups) != n
            or x.shape != (n, len(self.probes))
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or x.max() > 31
            or y.shape != (n, len(self.repairs))
            or y.dtype.kind != "b"
        ):
            raise ValueError(
                "Expected complete bounded categorical observations and Boolean success profiles"
            )
        if (
            type(min_groups) != int
            or min_groups < 1
            or any(
                type(v) not in (int, float) or not 0 <= v <= 1 for v in (minimum, price)
            )
        ):
            raise ValueError("Invalid support or cost parameters")
        if (
            mode not in ("adaptive", "greedy", "fixed")
            or not isinstance(schedule, (list, tuple))
            or (schedule and mode != "fixed")
        ):
            raise ValueError("Invalid planner")
        fixed = [self.probes.index(k) for k in schedule]
        if (
            len(fixed) > 3
            or len(fixed) != len(set(fixed))
            or sum(self._cost[j] for j in fixed) > self.budget
        ):
            raise ValueError("Invalid schedule")
        ctx = np.asarray([_id(k) for k in contexts])
        if len(set(ctx)) > 256:
            raise ValueError("Too many contexts")
        gid = np.unique([_id(s) for s in groups], return_inverse=True)[1]
        visits = 0

        def solve(idx, state, remaining, depth):
            nonlocal visits
            key = tuple(sorted(state))
            if key in cache:
                return cache[key]
            visits += 1
            if visits > 50000:
                raise ValueError("Search limit exceeded. Reduce contexts or bins")
            count = len(np.unique(gid[idx]))
            mask = sum(1 << j for j, _ in state)
            scores = y[idx].mean(0)
            possible = [j for j, bits in enumerate(self._needs) if bits & mask == bits]
            best = max(possible, key=lambda j: scores[j], default=None)
            if best is None or scores[best] <= minimum or count < min_groups:
                best = None
            value = 0.0 if best is None else float(scores[best]) - minimum
            node = [count, best, None, {}]
            if not depth or count < min_groups:
                return value, node
            options = (
                fixed[len(state) : len(state) + 1]
                if mode == "fixed"
                else range(len(self.probes))
            )
            for j in options:
                cost = self._cost[j]
                if mask & (1 << j) or cost > remaining:
                    continue
                cuts = {}
                total = -price * cost
                for v in np.unique(x[idx, j]):
                    child = idx[x[idx, j] == v]
                    path = state + ((j, int(v)),)
                    val, branch = solve(
                        child,
                        path,
                        remaining - cost,
                        depth - 1 if mode != "greedy" else 0,
                    )
                    cuts[str(v)] = branch
                    total += len(child) / len(idx) * val
                if mode == "fixed" or total > value + 1e-10:
                    value = total
                    node = [count, None, j, cuts]
            if mode == "greedy" and node[2] is not None and depth > 1:
                j = node[2]
                for v in node[3]:
                    child = idx[x[idx, j] == int(v)]
                    node[3][v] = solve(
                        child,
                        state + ((j, int(v)),),
                        remaining - self._cost[j],
                        depth - 1,
                    )[1]
            cache[key] = value, node
            return value, node

        roots = {}
        for c in np.unique(ctx):
            cache = {}
            roots[str(c)] = solve(np.flatnonzero(ctx == c), (), self.budget, 3)[1]
        self._roots = roots
        return dict(
            examples=n,
            groups=int(gid.max() + 1),
            contexts=len(roots),
            states=visits,
            mode=mode,
        )

    def _walk(self, context, observe, authorize):
        if self._roots is None:
            raise RuntimeError("Fit or load a policy")
        node = self._roots.get(_id(context))
        spent = 0
        path = []
        while node is not None:
            count, a, j, children = node
            if j is None:
                return Diagnosis(
                    self.repairs[a] if a is not None else None,
                    tuple(path),
                    spent,
                    count,
                    "propose" if a is not None else "insufficient support or utility",
                )
            name = self.probes[j]
            if authorize("probe", name) is not True:
                raise PermissionError("Probe denied")
            spent += self._cost[j]
            path.append(name)
            result = observe(name)
            if result is None:
                return Diagnosis(None, tuple(path), spent, 0, "observation unavailable")
            node = children.get(str(_code(result)))
        return Diagnosis(None, tuple(path), spent, 0, "unknown context or outcome")

    def diagnose(self, context, *, observe, authorize):
        """Observe only a permitted path after an externally confirmed failure."""
        if authorize("request", None) is not True:
            raise PermissionError("Request denied")
        return self._walk(context, observe, authorize)

    def repair(self, original, *, context, observe, attempt, verify, authorize):
        """Preserve confirmed successes, isolate one trial and return only verified results.

        Callbacks own snapshot isolation, actual access control and cost accounting.
        """
        if authorize("request", None) is not True:
            raise PermissionError("Request denied")
        verdict = verify(original)
        if verdict is True:
            return dict(action="preserve", answer=original, diagnosis=None)
        if verdict is not False:
            return dict(action="investigate", answer=None, diagnosis=None)
        if authorize("context", None) is not True:
            raise PermissionError("Context denied")
        proposal = self._walk(context(), observe, authorize)
        if proposal.repair is not None:
            name = proposal.repair
            if authorize("repair", name) is not True:
                raise PermissionError("Repair denied")
            candidate = attempt(name)
            if verify(candidate) is True:
                if authorize("return", name) is not True:
                    raise PermissionError("Release denied")
                return dict(action="repair", answer=candidate, diagnosis=proposal)
        return dict(action="investigate", answer=None, diagnosis=proposal)

    def save(self, path):
        """Persist the compiled decision tree without teaching rows."""
        if self._roots is None:
            raise RuntimeError("No policy")
        raw = json.dumps(
            dict(binding=self._binding, roots=self._roots), separators=(",", ":")
        ).encode()
        if len(raw) > 8 * 1024**2:
            raise ValueError("Oversized policy")
        write_once(Path(path), raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, sha256):
        """Restore only with a trusted digest, matching receiver and schema."""
        with Path(path).open("rb") as f:
            data = f.read(8 * 1024**2 + 1)
        if len(data) > 8 * 1024**2 or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("Wrong digest or size")
        doc = json.loads(data)
        if (
            not isinstance(doc, dict)
            or doc.get("binding") != self._binding
            or not isinstance(doc.get("roots"), dict)
            or not 1 <= len(doc["roots"]) <= 256
        ):
            raise ValueError("Invalid policy or receiver")

        def check(node, seen, left):
            if not isinstance(node, list) or len(node) != 4:
                raise ValueError("Invalid node")
            count, a, j, ch = node
            if (
                type(count) != int
                or not 1 <= count <= 65536
                or not isinstance(ch, dict)
            ):
                raise ValueError("Invalid support")
            if j is None:
                if ch or (
                    a is not None
                    and (
                        type(a) != int
                        or not 0 <= a < len(self.repairs)
                        or self._needs[a] & seen != self._needs[a]
                    )
                ):
                    raise ValueError("Invalid repair")
                return
            if (
                type(j) != int
                or not 0 <= j < len(self.probes)
                or a is not None
                or seen & (1 << j)
                or self._cost[j] > left
                or seen.bit_count() >= 3
                or not ch
            ):
                raise ValueError("Invalid probe")
            for key, child in ch.items():
                if key not in {str(z) for z in range(32)}:
                    raise ValueError("Invalid response")
                check(child, seen | (1 << j), left - self._cost[j])

        for k, node in doc["roots"].items():
            _id(k)
            check(node, 0, self.budget)
        self._roots = doc["roots"]
