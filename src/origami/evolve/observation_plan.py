"""Plan observation experiments for an unknown, repeatedly restorable start."""

from functools import lru_cache
from itertools import product
from math import log2
from .observation_rules import decode
from .system_models import _Stop


def _entropy(values):
    return sum(
        -(values.count(y) / len(values)) * log2(values.count(y) / len(values))
        for y in set(values)
    )


def _compile(p, rules, fee, mode):
    # Only keep the cheapest question for each partition. Include all learned
    # separating suffixes, even when the generic short experiments miss a pair.
    suffixes = (
        [()]
        if mode == "snapshot"
        else list(
            dict.fromkeys(
                [tuple(t) for t in p["experiments"]]
                + [(i,) for i in range(len(p["next"][0]))]
                + list(product(range(len(p["next"][0])), repeat=2))
            )
        )
    )
    n = p["dimension"]
    questions = {}
    subsets = [(i,) for i in range(len(rules))]
    if len(rules) > 1:
        subsets.append(tuple(range(len(rules))))
    for t in suffixes:
        dest = list(range(n))
        for a in t:
            dest = [p["next"][x][a] for x in dest]
        for group in subsets:
            indices = tuple(sorted({i for j in group for i in rules[j]["indices"]}))
            result = tuple(
                tuple((p["output"][s] >> j) & 1 for j in group) for s in dest
            )
            code = {}
            part = tuple(code.setdefault(val, len(code)) for val in result)
            if len(code) < 2:
                continue
            cost = fee(t, indices)
            if part not in questions or cost < questions[part][0]:
                questions[part] = (cost, t, indices, group, result)
    return list(questions.values())


def plan(p, rules, fee, mode="adaptive"):
    """Minimize mean single-snapshot cost for a uniform prior on the learned states."""
    q = _compile(p, rules, fee, mode)
    task = p["task"]
    exact = mode != "greedy" and p["dimension"] <= 10

    @lru_cache(maxsize=None)
    def visit(states):
        labels = tuple(task[i] for i in states)
        if len(set(labels)) == 1:
            return 0, 0, dict(states=list(states), answer=labels[0])
        options = []
        for idx, (cost, t, ports, group, response) in enumerate(q):
            bins = {}
            for i in states:
                bins.setdefault(response[i], []).append(i)
            if len(bins) < 2:
                continue
            if exact:
                score = 0
            else:
                residual = sum(
                    len(block) * _entropy([task[i] for i in block])
                    for block in bins.values()
                ) / len(states)
                gain = _entropy(labels) - residual
                score = (gain + 1e-6 * _entropy([response[i] for i in states])) / cost
            options.append((-score, cost, idx, bins))
        if not options:
            return 0, 0, dict(states=list(states), answer=None)
        best = None
        if not exact:
            options = [min(options)]
        for _, cost, idx, bins in options:
            charge, t, ports, group, _ = q[idx]
            total, worst = cost * len(states), 0
            branches = {}
            for key, block in bins.items():
                subtotal, high, node = visit(tuple(block))
                total += subtotal
                worst = max(worst, high)
                branches["".join(map(str, key))] = node
            rank = (total, cost + worst, idx)
            if best is None or rank < best[0]:
                best = rank, dict(
                    states=list(states),
                    steps=list(t),
                    ports=list(ports),
                    rules=list(group),
                    cost=charge,
                    branches=branches,
                )
        rank, node = best
        return rank[0], rank[1], node

    total, maximum, tree = visit(tuple(range(p["dimension"])))
    return dict(
        tree=tree,
        mean=total / p["dimension"],
        maximum=maximum,
        search="exact" if exact else "greedy",
        partitions=len(q),
    )


def run_plan(program, rules, margin, m):
    """Each question starts at the same unknown state, never at the previous endpoint."""
    node = program["tree"]
    path = []
    reason = None
    answer = None
    try:
        while "branches" in node:
            w = tuple(node["steps"])
            ids = tuple(node["ports"])
            if m.cost(w, ids) != node["cost"]:
                raise ValueError("The supplied prices no longer match the learned plan")
            chosen = [rules[i] for i in node["rules"]]
            votes = [0] * len(chosen)
            for _ in range(19):
                raw = m.read(w, ids)
                bits = decode(chosen, dict(zip(ids, raw)))
                votes = [v + 2 * b - 1 for v, b in zip(votes, bits)]
                if min(map(abs, votes)) >= margin:
                    break
            else:
                raise _Stop("uncertain observation")
            key = "".join(str(int(x > 0)) for x in votes)
            if key not in node["branches"]:
                raise _Stop("unexpected response")
            node = node["branches"][key]
            path.append(
                dict(
                    steps=list(w),
                    ports=list(ids),
                    result=key,
                    remaining=node["states"][:],
                )
            )
        if node["answer"] is None:
            raise _Stop("unresolved task")
        answer = node["answer"]
    except _Stop as exc:
        reason = str(exc)
    return dict(
        answer=answer,
        spent=m.spent,
        budget=m.cap,
        trace=path,
        observations=m.log,
        reason=reason,
    )
