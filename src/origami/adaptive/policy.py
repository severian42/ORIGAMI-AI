"""Pre-decision measurements. Nothing in this module accepts future logits."""

import math, re
import numpy as np
from ..binding.core import graph, literal, swapper
from ..completion.paths import features

ACTIONS = ("trust", "investigate", "intervene")


def sign(x):
    return 1 if x >= 0 else -1


def evidence(q, d, c, a):
    """Question-specific graph votes and responses to a hypothetical name exchange."""
    out = []
    for method in ("distinct", "inverse"):
        original = graph(q, d, c, method)
        counter = 0
        if a:
            swap = swapper(*a["anchors"])
            counter = graph(
                q,
                [s if i in a["endpoints"] else swap(s) for i, s in enumerate(d)],
                c,
                method,
            )
        out.append((original, counter))
    return out


def measure(r, base, anchor, kind):
    # base = two signed A-B margins on factual prompts. Each is aligned to candidate zero.
    q, d, c = r["question"], r["documents"], r["choices"]
    x, y = map(float, base)
    if not math.isfinite(x + y):
        raise ValueError("Non-finite base score")
    m = (x + y) / 2
    v = (x - y) / 2
    risk = 1 / (1 + abs(m))
    share = abs(v) / (abs(v) + abs(m) + 0.25)
    disagree = float((x < 0) != (y < 0))
    plain = [
        abs(m),
        risk,
        abs(v),
        share,
        disagree,
        min(abs(x), abs(y)),
        abs(x) - abs(y),
        len(d),
        len(q.split()),
        sum(len(s.split()) for s in d),
        float(anchor is not None),
    ]
    report = dict(
        margin=m, sensitivity=v, risk=risk, share=share, disagree=bool(disagree)
    )
    if kind == "basic":
        return plain, report
    z = evidence(q, d, c, anchor)
    oriented = sign(m)
    rel = []
    for a, b in z:
        diff = (a - b) * 0.5 * oriented
        fixed = (a + b) * 0.5 * oriented
        rel.extend([diff, fixed, abs(diff), abs(fixed), diff * risk, fixed * share])
    if anchor:
        marks = anchor["anchors"]
        src = [text for j, text in enumerate(d) if j not in anchor["endpoints"]]
        joint = sum(all(literal(x).search(s) for x in marks) for s in src)
        # distance asymmetry to a query clue in the connecting records
        query = features(q)[1]
        scores = []
        for x in marks:
            distances = []
            for s in src:
                ts = re.findall(r"[\w'-]+", s.casefold())
                for i, word in enumerate(ts):
                    if word == x.casefold():
                        distances.extend(
                            abs(i - j) for j, t in enumerate(ts) if t in query
                        )
            scores.append(1 / (1 + min(distances)) if distances else 0.0)
        bias = (scores[0] - scores[1]) * oriented
        counts = [sum(len(literal(x).findall(s)) for s in src) for x in marks]
        extra = [
            joint,
            float(joint == 1 and sum(counts) == 2),
            abs(counts[0] - counts[1]),
            bias,
            abs(bias),
        ]
    else:
        extra = [0.0] * 5
    rel.extend(
        extra
        + [
            float(
                bool(
                    re.search(r"\b(?:not|only|never|except|without|neither)\b", q, re.I)
                )
            )
        ]
    )
    report.update(
        graph=z, coincidences=extra[0], clean_pair=bool(extra[1]), proximity=extra[3]
    )
    return plain + rel, report


def fit(X, Y, lam):
    """Standardized ridge. Separate fix and harm heads and a trust estimate."""
    X = np.array(X, float)
    Y = np.array(Y, float)
    mean = X.mean(0)
    std = X.std(0).clip(0.05)
    z = (X - mean) / std
    beta = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (Y - Y.mean(0)))
    return dict(
        center=mean.tolist(),
        scale=std.tolist(),
        coef=beta.tolist(),
        bias=Y.mean(0).tolist(),
    )


def estimate(x, model):
    z = np.clip((np.array(x) - model["center"]) / model["scale"], -4.0, 4.0)
    b = np.clip(z @ np.asarray(model["coef"]) + model["bias"], 0, 1)
    correct = float(b[0])
    return dict(
        trust=correct,
        fix=np.minimum(b[1:3], 1 - correct).tolist(),
        harm=np.minimum(b[3:5], correct).tolist(),
    )


def forecast(row, base, anchor, profile):
    x, t = measure(row, base, anchor, profile["kind"])
    if "model" in profile:
        est = estimate(x, profile["model"])
        gains = [a - b for a, b in zip(est["fix"], est["harm"])]
        t.update(est)
    elif profile["kind"] == "orig":
        # Fixed, training-free preference. Compare nuisance and graph agreement.
        contrast = sum((a - b) * sign(t["margin"]) for a, b in t["graph"]) / 4
        s = t["share"] + 0.25 * t["disagree"]
        gains = [
            s + t["risk"] * 0.4 - 0.55,
            0.65 * s
            + 0.25 * t["clean_pair"]
            - 0.4 * contrast
            + 0.45 * t["risk"]
            - 0.65,
        ]
    else:
        s = {
            "margin": t["risk"],
            "dispersion": t["share"],
            "disagree": float(t["disagree"]) + 0.5 * t["risk"],
        }[profile["order"]]
        gains = [s if profile["action"] == i else -2.0 for i in [1, 2]]
    t["priority"] = gains
    return t


def allocate(trace, slots, force=False):
    if type(slots) != int or not 0 <= slots <= len(trace):
        raise ValueError("Invalid number of extra probe pairs")
    actions = [0] * len(trace)
    for j in sorted(range(len(trace)), key=lambda j: -max(trace[j]["priority"]))[
        :slots
    ]:
        v = trace[j]["priority"]
        if force or max(v) > 0:
            actions[j] = 1 + int(v[1] > v[0])
    return actions


def margin(base, extension=None):
    return float(np.mean(base if extension is None else [*base, *extension]))
