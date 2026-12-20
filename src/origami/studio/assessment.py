"""Measure reliability on complete groups, with abstentions counted as incomplete."""

from collections import Counter, defaultdict
from time import perf_counter
from .data import read, groups, separate, normalize
from .inference import RETRIEVAL


def category(row):
    return (
        ("docs" if row["documents"] else "story")
        + ("/choice/" if row["choices"] else "/text/")
        + row["skill"]
    )


def buckets(rows):
    out = defaultdict(list)
    for block in groups(rows):
        if len(set(map(category, block))) != 1:
            raise ValueError("One task type per group required")
        out[category(block[0])].extend(block)
    return out


def score(app, rows, route, limits):
    results = []
    complete = []
    states = Counter()
    via = Counter()
    changed = []
    same = []
    start = perf_counter()
    for block in groups(rows):
        correct = []
        targets = []
        for r in block:
            response = app.ask(
                r["prompt"],
                r["choices"],
                documents=r["documents"],
                skill=r["skill"],
                route=route,
                **limits,
            )
            y = r["choices"][r["answer"]] if r["choices"] else r["answer"]
            pred = response["answer"]
            hit = (
                pred == y
                if r["choices"]
                else pred is not None and normalize(pred) == normalize(y)
            )
            states[response["status"]] += 1
            via[response["route"]] += 1
            correct.append(hit)
            targets.append(y if r["choices"] else normalize(y))
            results.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    skill=r["skill"],
                    correct=hit,
                    prediction=pred,
                    target=y,
                    evidence=response["evidence"],
                    accepted=pred is not None,
                    route=response["route"],
                    status=response["status"],
                    calls=response["calls"],
                    tokens=response["prompt_tokens"] + response["generated_tokens"],
                    seconds=response["seconds"],
                )
            )
        complete.append(all(correct))
        for j in range(1, len(block)):
            (same if targets[0] == targets[j] else changed).append(
                correct[0] and correct[j]
            )
    n = len(rows)
    accepted = sum(v["accepted"] for v in results)
    hits = sum(v["correct"] for v in results)
    return dict(
        rows=n,
        groups=len(complete),
        complete=sum(complete),
        correct=hits,
        accuracy=hits / n,
        coverage=accepted / n,
        answered=accepted,
        errors=accepted - hits,
        accuracy_answered=hits / accepted if accepted else None,
        changed_pairs=len(changed),
        changed_correct=sum(changed),
        preserved_pairs=len(same),
        preserved_correct=sum(same),
        calls=sum(r["calls"] for r in results),
        tokens=sum(r["tokens"] for r in results),
        routes=dict(via),
        statuses=dict(states),
        seconds=perf_counter() - start,
        items=results,
    )


def evaluate(app, data, *, route="auto", **limits):
    rows = read(data)
    separate(rows, app._history)
    return _evaluate(app, rows, route, limits)


def _evaluate(app, rows, route, limits):
    by = buckets(rows)
    reports = {k: score(app, part, route, limits) for k, part in by.items()}
    return dict(
        route=route,
        tasks=reports,
        **{
            metric: sum(v[metric] for v in reports.values())
            for metric in (
                "rows",
                "correct",
                "groups",
                "complete",
                "answered",
                "errors",
                "calls",
                "tokens",
                "seconds",
            )
        },
    )


def calibrate(
    app, data, *, max_error=0.0, min_groups=3, max_calls=1, token_budget=None
):
    if (
        type(max_error) not in (float, int)
        or not 0 <= max_error <= 1
        or type(min_groups) != int
        or min_groups < 1
    ):
        raise ValueError("Invalid calibration thresholds")
    if type(max_calls) != int or max_calls not in (0, 1):
        raise ValueError("Use 0 or 1 model calls")
    start = perf_counter()
    rows = read(data)
    history = separate(rows, app._history)
    reports = {}
    policies = {}
    for key, part in buckets(rows).items():
        if not part[0]["choices"]:
            raise ValueError("Calibrate with labeled choice tasks")
        if len(groups(part)) < min_groups:
            raise ValueError(f"Need {min_groups} calibration groups for {key}")
        docs = bool(part[0]["documents"])
        options = [] if docs else ["compiler"]
        if app.model_id and max_calls:
            options += [
                "direct",
                *(RETRIEVAL if docs else ("hybrid", "lookup", "verify")),
            ]
        if not options:
            raise ValueError(
                "Document calibration requires a model and one permitted call"
            )
        scored = {}
        for name in options:
            s = score(
                app, part, name, dict(max_calls=max_calls, token_budget=token_budget)
            )
            s.pop("items")
            scored[name] = s
        feasible = [
            k
            for k, v in scored.items()
            if v["answered"] and v["errors"] / v["answered"] <= max_error
        ]

        def utility(name):
            v = scored[name]
            return (
                v["complete"],
                v["correct"],
                -v["errors"],
                -v["calls"],
                -v["tokens"],
            )

        best = max(feasible, key=utility) if feasible else "abstain"
        policies[key] = dict(route=best, tokens=token_budget)
        reports[key] = scored
    return app._derive(
        history=history,
        plan=policies,
        report=dict(
            operation="calibration",
            pilot=reports,
            calls=sum(v["calls"] for group in reports.values() for v in group.values()),
            tokens=sum(
                v["tokens"] for group in reports.values() for v in group.values()
            ),
            chosen=policies,
            max_error=max_error,
            min_groups=min_groups,
            seconds=perf_counter() - start,
        ),
    )


def compare(candidate, reference, data, *, protect=(), **limits):
    """Pair on the same requests. Aggregate by group and expose offsetting gains and losses."""
    if not isinstance(protect, (tuple, list, set)):
        raise TypeError("Use a list of protected skills")
    rows = read(data)
    separate(rows, reference._history)
    separate(rows, candidate._history)
    if set(protect) - {r["skill"] for r in rows}:
        raise ValueError("Missing protected skill in check")
    left = _evaluate(reference, rows, "auto", limits)
    right = _evaluate(candidate, rows, "auto", limits)
    effects = {}
    lost = []
    gained = []
    new_errors = []
    protected = []
    for key, before in left["tasks"].items():
        after = right["tasks"][key]
        sets = defaultdict(list)
        for b, a in zip(before["items"], after["items"], strict=True):
            if b["id"] != a["id"]:
                raise ValueError("Unaligned observations")
            sets[a["group"]].append((b, a))
            damaged = b["correct"] and not a["correct"]
            unsafe = (
                a["accepted"]
                and not a["correct"]
                and (b["correct"] or not b["accepted"])
            )
            if damaged:
                lost.append(a["id"])
            if not b["correct"] and a["correct"]:
                gained.append(a["id"])
            if unsafe:
                new_errors.append(a["id"])
            if a["skill"] in protect and (damaged or unsafe):
                protected.append(a["id"])
        changes = [
            int(all(a["correct"] for b, a in pairs))
            - int(all(b["correct"] for b, a in pairs))
            for pairs in sets.values()
        ]
        effects[key] = dict(
            groups=len(changes),
            gained=changes.count(1),
            lost=changes.count(-1),
            delta_complete=sum(changes) / len(changes),
            delta_correct=after["correct"] - before["correct"],
            delta_calls=after["calls"] - before["calls"],
            delta_tokens=after["tokens"] - before["tokens"],
        )
    return dict(
        reference={k: v for k, v in left.items() if k != "tasks"},
        candidate={k: v for k, v in right.items() if k != "tasks"},
        tasks=effects,
        gained=gained,
        lost=lost,
        new_errors=new_errors,
        protected_damage=protected,
    )
