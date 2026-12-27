"""Short, reversible probes of four ways to reuse the same previous skill."""

from __future__ import annotations

import math
import random
from time import perf_counter
import numpy as np

from .episodes import encode, delta
from ..learning.generative import divergence

# The order also breaks exact ties, with the least carryover first.
ACTIONS = {
    "neither": (False, False),
    "examples": (False, True),
    "weights": (True, False),
    "both": (True, True),
}
STEPS = 2


def split(n, seed):
    if n < 4 or n % 2:
        raise ValueError("Need at least two complete teaching pairs")
    ids = list(range(0, n, 2))
    random.Random(seed).shuffle(ids)
    count = min(4, len(ids) // 2)
    return ids[count:], ids[:count]


def read(net, batch):
    """Measure actual correct token probabilities and the first fork of each pair."""
    rows = []
    for i in range(0, len(batch), 2):
        pair = batch[i : i + 2]
        _, pos, a, b = divergence(pair)[0]
        # The two prefixes are identical through pos - 1. No answer suffix is visible.
        logp = net._teacher([pair])[0]
        if net.backend == "hf":
            logp = logp.detach().cpu().float().numpy()
        else:
            logp = np.asarray(logp)
        out = []
        for j, (_, ids, *_) in enumerate(pair):
            u, v = (a, b) if j == 0 else (b, a)
            ll = logp[j, np.arange(len(ids)), ids]
            out.append(
                dict(
                    nll=-float(np.mean(ll)),
                    margin=float(logp[j, pos, u] - logp[j, pos, v]),
                )
            )
        rows.append(out)
    return rows


def contrasts(measurement):
    """Separate motion with the change of prompt from preference for one code."""
    m = np.array([[r["margin"] for r in pair] for pair in measurement], dtype=float)
    response = m.mean(axis=1)
    bias = np.abs(m[:, 0] - m[:, 1]) / 2
    return dict(
        signal=float(response.mean()),
        bias=float(bias.mean()),
        weakest=float(np.min(m, axis=1).mean()),
        # Loss for choosing the correct token conditional on emitting one
        # of the two alternatives. Sequence formatting can dominate token NLL.
        conditional_nll=float(np.logaddexp(0.0, -m).mean()),
    )


def diagnostics(pilot):
    """Compact, reproducible measurements. No prompts, labels or responses."""
    if not pilot:
        return {}
    keys = ("scores", "seconds", "rule", "action", "work", "abstain")
    return {
        **{k: pilot[k] for k in keys},
        "trials": {
            k: dict(
                **contrasts(t["pairs"]),
                nll=loss(t["pairs"], "pilot_ce"),
                norm=t["norm"],
            )
            for k, t in pilot["readings"].items()
        },
    }


def loss(measurement, rule):
    """Nats. Penalize an answer bias shared by both prompts through the weaker margin."""
    if rule not in ("predictive", "pilot_ce"):
        raise ValueError("Unknown pilot rule")
    scores = []
    for pair in measurement:
        if len(pair) != 2 or any(
            type(r[k]) not in (int, float)
            or not math.isfinite(r[k])
            or (k == "nll" and r[k] < 0)
            for r in pair
            for k in ("nll", "margin")
        ):
            raise ValueError("Invalid pilot measurements")
        score = sum(r["nll"] for r in pair) * 0.5
        if rule == "predictive":
            score += 0.5 * float(np.logaddexp(0.0, -min(r["margin"] for r in pair)))
        scores.append(score)
    if not scores:
        raise ValueError("Empty pilot")
    return sum(scores) / len(scores)


def decide(readings, rule, limit):
    if set(readings) != set(ACTIONS):
        raise ValueError("Incomplete trial menu")
    scores = {}
    for k in ACTIONS:
        trial = readings[k]
        norm = trial["norm"]
        if type(norm) not in (int, float) or not math.isfinite(norm) or norm < 0:
            raise ValueError("Invalid trial norm")
        measurement = loss(trial["pairs"], rule)
        if not math.isfinite(measurement):
            raise ValueError("Nonfinite pilot loss")
        scores[k] = measurement if norm <= limit else None
    viable = [k for k in ACTIONS if scores[k] is not None]
    selected = min(viable, key=scores.get) if viable else "neither"
    return dict(action=selected, scores=scores, abstain=not viable)


def forecast(net, base, previous, teach, replay, cfg, check):
    """No development, qualification or test inputs. Always leave the base restored."""
    tick = perf_counter()
    old = dict(net.work)
    train, hold = split(len(teach), cfg["seed"])
    rng = random.Random(cfg["seed"])
    batches = [rng.choices(train, k=cfg["batch"] // 2) for _ in range(STEPS)]
    trials = {}
    try:
        rows = encode(net, teach)
        query = [z for i in hold for z in rows[i : i + 2]]
        for action, (weights, examples) in ACTIONS.items():
            check()
            net.fold.restore(previous if weights else base)
            reference = (
                encode(net, replay) if examples else rows[train[0] : train[0] + 2]
            )
            before = net._teacher([reference])[0]
            optimizer = net._optimizer()
            for ids in batches:
                check()
                batch = [z for i in ids for z in rows[i : i + 2]]
                net._step(batch, reference, before, None, len(ids), optimizer)
                net.work["updates"] += 1
            trials[action] = dict(pairs=read(net, query), norm=net.fold.relative())
    finally:
        net.fold.restore(base)
    rule = cfg["inheritance"]
    pick = decide(trials, rule, cfg["max_norm"])
    return dict(
        rule=rule,
        fit_pairs=train,
        hold_pairs=hold,
        batches=batches,
        readings=trials,
        work=delta(net, old),
        seconds=perf_counter() - tick,
        **pick,
    )


def verify(record, n, cfg):
    """Recount recorded evidence. Reproducing logits still requires the original model."""
    work = record["work"]
    nonfit = {
        "decode_positions",
        "scope_positions",
        "embedding_positions",
        "candidates",
    }
    if (
        type(record["seconds"]) not in (float, int)
        or not math.isfinite(record["seconds"])
        or record["seconds"] < 0
        or set(work) != nonfit | {"fit_positions", "vocab_rows", "updates"}
        or any(type(x) is not int or x < 0 for x in work.values())
        or any(work[k] for k in nonfit)
        or min(work["fit_positions"], work["vocab_rows"]) <= 0
    ):
        raise ValueError("Invalid pilot cost")
    train, hold = split(n, cfg["seed"])
    rng = random.Random(cfg["seed"])
    batches = [rng.choices(train, k=cfg["batch"] // 2) for _ in range(STEPS)]
    choice = decide(record["readings"], cfg["inheritance"], cfg["max_norm"])
    if (
        record["fit_pairs"] != train
        or record["hold_pairs"] != hold
        or record["batches"] != batches
        or record["rule"] != cfg["inheritance"]
        or record["work"]["updates"] != STEPS * len(ACTIONS)
        or any(len(r["pairs"]) != len(hold) for r in record["readings"].values())
        or any(record[k] != v for k, v in choice.items())
    ):
        raise ValueError("Cannot reproduce inheritance decision")
    return choice["action"]
