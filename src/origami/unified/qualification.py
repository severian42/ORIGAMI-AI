"""Replay decisions from private outputs without opening a model or releasing weights."""

from __future__ import annotations
from math import isfinite
from random import Random

import numpy as np

from ..evolve.job import _key
from .balance import priorities


def _require(ok, field):
    if not ok:
        raise ValueError(f"Inconsistent consolidation record ({field})")


def schedule(sizes, epochs, seed):
    """A schedule independent of scores, initialization and skill insertion order."""
    rng = Random(seed)
    names = sorted(sizes)
    width = max(sizes.values())
    if any(type(x) is not int or x < 1 for x in sizes.values()):
        raise ValueError("Missing pair count")
    for _ in range(epochs):
        indices = {}
        for name in names:
            count = sizes[name]
            indices[name] = []
            while len(indices[name]) < width:
                indices[name].extend(rng.sample(range(count), count))
        yield [
            [[name, indices[name][j]] for name in rng.sample(names, len(names))]
            for j in range(width)
        ]


def _step(step, batch, policy):
    _require(step["batch"] == batch, "exposure")
    a, b = (np.asarray(step[k], dtype=float) for k in ("contrast", "bias"))
    _require(a.shape == b.shape == (len(batch),), "pair count")
    gaps = np.column_stack((a + b, a - b)).reshape(-1)
    g = step.get("guidance")
    stats = priorities(step["ce"], step["worst"], gaps, policy, g)
    for key in ("weak", "weight"):
        _require(np.allclose(stats[key], step[key], rtol=2e-5, atol=1e-6), key)
    loss = np.average(
        np.reshape(stats["ce"], (-1, 2)).mean(axis=1), weights=stats["weight"]
    )
    if g is not None:
        floor = np.asarray(g["floor"])
        loss += (
            g["strength"]
            * np.where(floor > 0, np.maximum(0.0, floor - gaps), 0.0).mean()
        )
    _require(np.isclose(loss, step["loss"], rtol=5e-5, atol=1e-6), "weighted loss")


def verify_decisions(
    report,
    teach,
    development,
    *,
    audit,
    protected,
    checkers=None,
    version=None,
    sha256,
    transfer=None,
):
    """Recompute schedule, weighting, selection, losses and vetoes using a trusted report digest."""
    from .shared import _assess, _exact, _rank, _reasons, _validate_pairs

    r = report
    _require(_key(r) == sha256, "report digest")
    if checkers is None:
        checkers, version = {}, "exact-v1"
    _require(
        r["input_hash"] == _key([teach, development, audit, protected, version]),
        "input hash",
    )
    keys = set(development)
    _require(set(audit) == keys == set(r["skills"]) and set(teach) <= keys, "tasks")
    checks = {k: checkers.get(k, _exact) for k in keys}
    for panel in (teach, development, audit):
        _validate_pairs(panel, checks)
    guards = {k: _exact for k in protected}
    sizes = {k: len(teach.get(k, [])) // 2 + r["replayed"].get(k, 0) for k in keys}
    _require(
        set(r["replayed"]) <= keys
        and all(type(n) is int and 1 <= n <= 32 for n in r["replayed"].values()),
        "verified replay counts",
    )
    _require(type(r["epochs"]) is int and 0 <= r["epochs"] <= 12, "epoch count")
    batches = list(schedule(sizes, r["epochs"], r["seed"]))
    options = (
        ("inherit", "fresh")
        if r["initialization"] == "adaptive"
        else (r["initialization"],)
    )
    skipped = r["epochs"] == 0
    if skipped:
        _require(
            "homeostasis" in r
            and r["initialization"] == "inherit"
            and r["chosen"] == r["initial"]
            and r["before"] == r["after"]
            and r["guard"] == r["previous_guard"]
            and not r["passed"]
            and r["transfer"] is not None
            and r["transfer"]["before"] == r["transfer"]["after"]
            and r.get("reference") == r.get("observation"),
            "unchanged parent",
        )
    chosen = r["selected_start"]
    _require(
        chosen in options and set(r["alternatives"]) == set(options) - {chosen}, "paths"
    )
    trials = {chosen: r["trace"], **r["alternatives"]}
    ranks = {}
    for key in options:
        trial = trials[key]
        _require(trial["start"] == r["trace"]["start"], "development baseline")
        metrics = []
        for i, (epoch, expected) in enumerate(
            zip(trial["rounds"], batches, strict=True), 1
        ):
            _require(
                epoch["epoch"] == i
                and isfinite(epoch["norm"])
                and 0 <= epoch["norm"] <= r["norm_cap"],
                "epoch",
            )
            for step, batch in zip(epoch["steps"], expected, strict=True):
                _step(step, batch, r["policy"])
            score = _assess(development, trial["start"], epoch["outputs"], checks)
            _require(score == epoch["dev"], "development answers")
            metric = _rank(score)
            if "selector" in r.get("windows", {}):
                from .tracking import rank_nominee

                metric = rank_nominee(
                    metric, epoch, set(r["previous_skills"]), r["windows"]["selector"]
                )
            metrics.append(metric)
        if skipped:
            _require(trial["selected"] == 0, "no checkpoint")
            ranks[key] = ()
            continue
        _require(trial["selected"] == 1 + metrics.index(max(metrics)), "checkpoint")
        ranks[key] = max(metrics)
    _require(max(options, key=ranks.get) == chosen, "initialization")
    trace = trials[chosen]
    _require(
        skipped or trace["rounds"][trace["selected"] - 1]["identifier"] == r["chosen"],
        "adapter",
    )
    steps = len(options) * sum(map(len, batches))
    _require(
        r["total_work"]["updates"] == r["work"]["updates"] == steps
        and steps <= r["max_updates"],
        "budget",
    )
    scores = _assess(audit, r["before"], r["after"], checks)
    routed = _assess(
        {k: audit[k] for k in r["routed"]}, r["routed"], r["after"], checks
    )
    base = _assess(protected, r["base_guard"], r["guard"], guards)
    prior = _assess(protected, r["previous_guard"], r["guard"], guards)
    for key, value in (
        ("scores", scores),
        ("routes", routed),
        ("guards", base),
        ("prior_guards", prior),
    ):
        _require(r[key] == value, key)
    reasons = _reasons(set(r["previous_skills"]), scores, routed, base, r["min_pairs"])
    reasons.extend(f"{k}: prior protection" for k, v in prior.items() if v["lost"])
    extra = r.get("transfer")
    _require((transfer is None) == (extra is None), "transfer presence")
    if extra is not None:
        _require(
            extra["inputs"] == _key(transfer)
            and set(extra["routed"]) == set(r["routed"]),
            "transfer inputs",
        )
        more = transfer_outcomes(
            transfer,
            extra["before"],
            extra["after"],
            extra["routed"],
            checks,
            set(r["previous_skills"]),
        )
        _require(all(extra[k] == v for k, v in more.items()), "transfer score")
        reasons.extend(more["reasons"])
    _require(
        sorted(reasons) == sorted(r["reasons"]) and r["passed"] is (not reasons), "veto"
    )
    if "homeostasis" in r:
        from .homeostasis import verify_cycle

        verify_cycle(r, development, audit, protected, transfer, checks, sizes)
    else:
        _require(
            not any(
                "guidance" in s
                for tr in trials.values()
                for ep in tr["rounds"]
                for s in ep["steps"]
            ),
            "unexpected guidance",
        )
    from .windows import verify_windows

    verify_windows(r, trace, development, checks)
    return r["passed"]


def transfer_outcomes(panel, previous, proposal, named, checks, old):
    """A family is two opposing requests repeated in a second presentation."""
    from .shared import _compare, _validate_pairs

    _validate_pairs(panel, checks)
    scores = {}
    veto = []
    if (
        set(panel) != set(previous)
        or set(panel) != set(proposal)
        or not set(named) <= set(panel)
    ):
        raise ValueError("Incomplete transfer panel")
    for k, rows in panel.items():
        if not rows or len(rows) % 4:
            raise ValueError("Transfer needs complete groups of four")
        check = checks[k]
        for i in range(0, len(rows), 4):
            for a, b in zip(rows[i : i + 2], rows[i + 2 : i + 4], strict=True):
                if (
                    check(a["answer"], b["answer"]) is not True
                    or check(b["answer"], a["answer"]) is not True
                ):
                    raise ValueError("Align the two answers in both renditions")
        a = _compare(rows, previous[k], check)
        b = _compare(rows, proposal[k], check)
        anchor = _compare(rows, named[k], check) if k in named else [False] * len(rows)

        def count(mask):
            return sum(all(mask[j : j + 4]) for j in range(0, len(mask), 4))

        lost = sum((p or q) and not y for p, q, y in zip(a, anchor, b, strict=True))
        scores[k] = dict(
            total=len(rows) // 4, before=count(a), after=count(b), lost=lost
        )
        if lost:
            veto.append(f"{k}: lost transfer answers")
        if k in old and not any(a) and not any(anchor):
            veto.append(f"{k}: no prior transfer success")
        if k not in old and count(b) <= count(a):
            veto.append(f"{k}: no new transfer family")
    if set(panel) == set(old) and not any(
        v["after"] > v["before"] for v in scores.values()
    ):
        veto.append("no transfer family gained")
    return dict(scores=scores, reasons=veto)
