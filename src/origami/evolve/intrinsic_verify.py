"""Counterfactual verification for two-record decisions. No gold labels at inference."""

from __future__ import annotations
from pathlib import Path
import re
import numpy as np
from .correction import parse_record, _TAG, _SUFFIX, ReceiverCorrector
from .nexus import digest, _atomic, _read

_VOCAB = (("A", "B"), ("Alex", "Sam"))
_INDEX = re.compile(
    r"\b(?:first|second|last|top|bottom|previous|next|above|below|earlier|later|line|listed|before|after|ordered|position|former|latter|left|right|initial|final|opening|closing|upper|lower|preceding|following|start|end|head|tail)\b",
    re.I,
)
_BOUND = 128


def _views(prompt):
    parsed = parse_record(prompt)
    if parsed is None:
        return None
    pair, _ = parsed
    a, b, q, _ = prompt.split("\n")
    q = q[: -len(_SUFFIX)]
    rows = [_TAG.sub("{}", t) for t in (a, b)]
    # Do not rewrite aliases referred to elsewhere. No user text is interpreted
    # as a template. Sort *after* removing identifiers to fix the probe order.
    if (
        any("{" in t or "}" in t for t in (a, b, q))
        or rows[0].casefold() == rows[1].casefold()
    ):
        return None
    if _TAG.search(q) or re.search(r"\b(?:Alex|Sam)\b", prompt, re.I):
        return None
    flip = int(rows[0] > rows[1])
    if flip:
        rows.reverse()
    probes = []
    # Orientation: screen, with/without question, display order, name assignment.
    for screen, (x, y) in enumerate(_VOCAB):
        for query in (q, "Which one?"):
            for rev in (0, 1):
                for swap in (0, 1):
                    codes = (y, x) if swap else (x, y)
                    lines = [r.replace("{}", code) for r, code in zip(rows, codes)]
                    if rev:
                        lines.reverse()
                    if screen == 0:
                        text = "\n".join(lines + [query + _SUFFIX, "Answer:"])
                    else:
                        text = (
                            "Question: "
                            + query
                            + "\nFacts:\n"
                            + "\n".join(lines)
                            + "\nAnswer with Alex or Sam.\nAnswer:"
                        )
                    probes.append(text)
    # A label-free readout. Ask how strongly each fact predicts this
    # question, and conversely how the question changes that fact's likelihood.
    facts = [r.replace("{}", "Morgan") for r in rows]
    reverse = [("Fact: " + f + "\nQuestion:", " " + q) for f in facts]
    for query in (q, "Which one?"):
        reverse += [
            ("Question: " + query + "\nAnswer: Morgan.\nFact:", " " + f) for f in facts
        ]
    return dict(
        pair=pair,
        orientation=1 - 2 * flip,
        position=bool(_INDEX.search(q)),
        probes=probes,
        reverse=reverse,
    )


def _coordinates(gaps, orientation):
    """Walsh coefficients on names and display order, aligned to input fact 1."""
    v = np.asarray(gaps, float)
    if v.shape != (16, 4) or not np.isfinite(v).all() or orientation not in (-1, 1):
        raise ValueError("Bad response table")
    v = v.reshape(2, 2, 2, 2, 4)
    odd = (v[:, :, :, 0] - v[:, :, :, 1]) * 0.5 * orientation
    even = (v[:, :, :, 0] + v[:, :, :, 1]) * 0.5
    # Each row below is [reading style, order, depth]. Any additive
    # option preference independent of assignment cancels in odd.
    active = odd[:, 0]
    null = odd[:, 1]
    causal = active - null
    return dict(
        active=active,
        null=null,
        causal=causal,
        choice_bias=even[:, 0],
        relation=causal.mean(1),
        order=(causal[:, 0] - causal[:, 1]) * 0.5,
    )


def _load_observer():
    from .intrinsic_verify_mlx import Observer

    return Observer


def _signals(plan, record):
    orient = plan["orientation"]
    c = _coordinates(record["gaps"], orient)
    ll = record["likelihood"]
    if len(ll) != 6 or any(not len(x) or not np.isfinite(x).all() for x in ll):
        raise ValueError("Need six finite likelihood vectors")
    f = np.asarray([sum(x) for x in ll], float).reshape(3, 2)
    forward, conditional, null = (f[:, 0] - f[:, 1]) * orient
    reverse = conditional - null
    active = c["active"].mean(1)
    relation = c["relation"]

    # Disjoint readouts of the same model. Signs always refer to the
    # first input record. A positive margin means the first code.
    def signed_floor(vals):
        x = np.asarray(vals).ravel()
        return max(0.0, float(x.min())) + min(0.0, float(x.max()))

    x = relation[:, -1]
    traj = relation[:, 1:].mean(1)
    blind = np.array([forward, reverse])
    match = signed_floor(blind)
    term = signed_floor(x)
    stable = signed_floor(traj)
    signal = signed_floor([term, stable, match])
    # Confidence is capped by the weakest reading channel. Score in
    # relative log likelihood, never a calibrated probability.
    score = dict(
        intrinsic=signal,
        active=signed_floor([*active[:, -1], *active[:, 1:].mean(1), match]),
        terminal=signed_floor([term, match]),
        no_support=signed_floor([term, stable]),
        code_free=match,
        ensemble=signed_floor([*active[:, -1], match]),
        pooled=active[:, -1].mean(),
        margin=relation[:, -1].mean(),
        lexical=record["features"][1],
        likelihood=(forward + reverse) * 0.5,
        robust=signed_floor([*c["causal"][:, :, -1].ravel(), match]),
        consensus=signed_floor([term, stable, match, *active[:, -1]]),
    )
    # Signed, orientation-equivariant, regularized linear comparator.
    arr = np.r_[
        active.ravel(),
        relation.ravel(),
        blind,
        record["features"][:2],
        (c["active"][:, 0] - c["active"][:, 1]).ravel(),
        c["order"].ravel(),
    ]
    return {k: float(v) for k, v in score.items()}, arr


def _trace(plan, record):
    c = _coordinates(record["gaps"], plan["orientation"])
    f = np.array([sum(x) for x in record["likelihood"]]).reshape(3, 2)
    u, v, w = (f[:, 0] - f[:, 1]) * plan["orientation"]
    return dict(
        relation=c["relation"].tolist(),
        order=c["order"].tolist(),
        question_given_fact=float(u),
        fact_given_question=float(v - w),
        screen_order=["codes", "aliases"],
        blocks_remaining=[6, 3, 1, 0],
    )


_CLAUSE = re.compile(
    r"\s+(?:while|although|whereas|because|when|even though|despite|but|unless|after|before)\s+",
    re.I,
)
_METHODS = (
    "intrinsic",
    "active",
    "terminal",
    "no_support",
    "code_free",
    "ensemble",
    "pooled",
    "margin",
    "lexical",
    "likelihood",
    "robust",
    "consensus",
    "ridge",
)


def _core(prompt):
    """Require support with and without an optional dependent clause."""
    a, b, q, end = prompt.split("\n")
    facts = []
    for t in (a, b):
        before = _CLAUSE.split(t, 1)[0]
        facts.append(t if before == t else before.rstrip(" ,:;") + ".")
    if facts == [a, b]:
        return None
    p = "\n".join(facts + [q, end])
    other = _views(p)
    if other is None or other["pair"] != parse_record(prompt)[0]:
        return False
    return p


def _observation_key(plan):
    return digest([plan["probes"], plan["reverse"]])


def _restriction(prompt, plan, scope):
    if scope not in ("records", "transfer"):
        raise ValueError("Choose records or transfer")
    if plan is None:
        return "unsupported"
    if plan["position"]:
        return "position"
    a, b, q, _ = prompt.split("\n")
    if scope == "records" and (
        "_" in q or any(re.match(r"^\s*[A-Z][.):]\s", x) for x in (a, b))
    ):
        return "different_task"
    if _core(prompt) is False:
        return "uncertain_clause"
    return None


def _fit_ridge(x, y):
    scale = np.maximum(np.sqrt(np.mean(x * x, axis=0)), 0.03)
    z = x / scale
    return np.linalg.solve(z.T @ z + len(x) * 0.1 * np.eye(z.shape[1]), z.T @ y) / scale


def _fit_policy(state, prompts, answers, records):
    if not 16 <= len(prompts) <= 1024 or len(set(prompts)) != len(prompts):
        raise ValueError("Provide 16–1024 distinct labeled development prompts")
    rows = []
    seen = set()
    keys = set()
    for p, gold, record in zip(prompts, answers, records, strict=True):
        plan = _views(p)
        if plan is None or gold not in plan["pair"]:
            raise ValueError("Invalid calibration labels or record shape")
        seen.add(digest(p))
        key = _observation_key(plan)
        keys.add(key)
        if _restriction(p, plan, "records"):
            continue
        z, x = _signals(plan, record)
        rows.append((key, z, x, 1 if plan["pair"][0] == gold else -1))
    if (
        len({r[0] for r in rows}) < 8
        or min(sum(r[3] == s for r in rows) for s in (-1, 1)) < 4
    ):
        raise ValueError("Need varied evidence and both answer positions")
    x = np.stack([r[2] for r in rows])
    y = np.asarray([r[3] for r in rows], float)
    # Keep every relabeling of an observation together during cross-fitting.
    ids = {h: i % 4 for i, h in enumerate(sorted(set(r[0] for r in rows)))}
    folds = np.array([ids[r[0]] for r in rows])
    for fold in range(4):
        use = folds != fold
        beta = _fit_ridge(x[use], y[use])
        for i in np.flatnonzero(~use):
            rows[i][1]["ridge"] = float(x[i] @ beta)
    settings = {}
    for key in _METHODS:
        margins = y * np.array([v[1][key] for v in rows])
        # Clear the largest observed wrong direction and an additional buffer.
        # Ties preserve. If no useful evidence survives, disable this rule.
        positive = margins[margins > 0]
        scale = float(np.median(positive)) if len(positive) else 0.0
        limit = max(0.0, -float(margins.min()), 0.25 * scale) + 0.10 * scale
        count = int((margins > limit).sum())
        settings[key] = dict(
            threshold=limit if count else None,
            supported=count,
            observed_errors=int((margins < 0).sum()),
        )
    return dict(
        schema="origami.verify.1",
        state=state,
        seen=sorted(seen),
        views=sorted(keys),
        n=len(rows),
        settings=settings,
        beta=_fit_ridge(x, y).tolist(),
    )


def _validate(config, state):
    if config.get("schema") != "origami.verify.1" or config.get("state") != state:
        raise ValueError("Verification policy does not match this receiver")
    b = np.asarray(config["beta"], float)
    if (
        b.shape != (36,)
        or not np.isfinite(b).all()
        or set(config["settings"]) != set(_METHODS)
    ):
        raise ValueError("Incomplete verification policy")
    if not (
        16 <= len(config["seen"]) <= 1024
        and 8 <= len(config["views"]) <= 1024
        and all(
            isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h)
            for h in config["seen"] + config["views"]
        )
    ):
        raise ValueError("Bad calibration provenance")
    for v in config["settings"].values():
        lim = v["threshold"]
        if lim is not None and (type(lim) not in (int, float) or not 0 <= lim <= 1e6):
            raise ValueError("Invalid evidence threshold")


def _scores(plan, record, cfg):
    z, x = _signals(plan, record)
    z["ridge"] = float(x @ np.asarray(cfg["beta"]))
    if not np.isfinite(list(z.values())).all():
        raise ArithmeticError("Nonfinite verification")
    return z


def _vote(method, scores, short, cfg):
    threshold = cfg["settings"][method]["threshold"]
    score = scores[method]
    if threshold is None:
        return 0, "disabled"
    if abs(score) <= threshold:
        return 0, "insufficient_support"
    if short is not None:
        other = short[method]
        if other * score <= 0 or abs(other) <= threshold:
            return 0, "clause_conflict"
    return (1 if score > 0 else -1), "supported"


def _opposite(plan, native):
    pair = plan["pair"]
    if native["text"] in pair:
        return native["text"]
    return pair[int(native["scores"][0] < native["scores"][1])]
