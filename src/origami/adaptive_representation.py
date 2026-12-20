"""Opt-in receiver controller. The forecast concerns a block of training.

Requires labeled, paired monitor examples distinct from training and evaluation.
The four profiles are native, erased, boosted and equal-length rotated boost.
Only decisions c and o modify the adapter. Stop preserves the current checkpoint.
"""

import numpy as np

MODES = ("history", "native", "hidden", "suffix", "absolute", "orig")
ACTIONS = ("c", "o")


def measure(hidden, profiles, labels, direct):
    """Read two counterfactual quartets per world. Return labeled measurements."""
    h = np.asarray(hidden, dtype=float)
    p = np.asarray(profiles, dtype=float)
    y = np.asarray(labels)
    direct = np.asarray(direct, bool)
    if (
        h.ndim != 2
        or len(h) != len(direct) * 8
        or p.shape != (4, len(h), 3)
        or y.shape != (len(h),)
        or direct.ndim != 1
        or not direct.any()
        or direct.all()
    ):
        raise ValueError("Expected direct and multi-link worlds of eight")
    if not (np.isfinite(h).all() and np.isfinite(p).all()):
        raise ValueError("Non-finite monitor")
    yy = y.reshape(-1, 8)
    if (
        not np.array_equal(yy, yy[:, [0, 1, 1, 0, 0, 1, 1, 0]])
        or (yy[:, 0] == yy[:, 1]).any()
    ):
        raise ValueError("Expected ABBA ABBA")
    x = h.reshape(-1, 2, 4, h.shape[1])
    a, b, c, d = x.transpose(2, 0, 1, 3)
    u = (a - b - c + d) / 4

    def cosine(v, w):
        return (v * w).sum(-1) / np.maximum(
            1e-12, np.linalg.norm(v, axis=-1) * np.linalg.norm(w, axis=-1)
        )

    stable = cosine(u[:, 0], u[:, 1])
    quality = (cosine(a - b, d - c) + cosine(a - c, d - b)).mean(1) / 2
    share = (
        4
        * (u * u).sum((1, 2))
        / np.maximum(1e-12, ((x - x.mean(2, keepdims=True)) ** 2).sum((1, 2, 3)))
    )
    hits = (p[:, :, 0] == y).reshape(4, -1, 8)
    per_world = np.stack(
        (hits.all(2), hits.mean(2), p[:, :, 1].reshape(4, -1, 8).mean(2)), axis=-1
    )
    out = {}
    for name, mask in (("target", ~direct), ("protected", direct)):
        native, erase, boost, rotate = per_world[:, mask].mean(1)
        out[name] = dict(
            quality=float(quality[mask].mean()),
            stability=float(stable[mask].mean()),
            share=float(share[mask].mean()),
            native=native.tolist(),
            erase=erase.tolist(),
            boost=boost.tolist(),
            rotate=rotate.tolist(),
            used=(native - erase).tolist(),
            specific=(boost - rotate).tolist(),
            placebo=(rotate - native).tolist(),
        )
    return out


def features(path, summary, mode):
    """Absolute and ORIG span the same linear space before regularization."""
    if mode not in MODES or any(a not in ACTIONS for a in path):
        raise ValueError("Bad controller mode or path")
    x = [len(path), path.count("o"), int(path.endswith("o"))]
    if mode != "history":
        for label in ("target", "protected"):
            z = summary[label]
            x += z["native"]
            if mode in ("hidden", "orig", "absolute"):
                x.extend(z[k] for k in ("quality", "stability", "share"))
            if mode in ("orig", "suffix", "absolute"):
                for key in (
                    ("erase", "boost", "rotate")
                    if mode == "absolute"
                    else ("used", "specific", "placebo")
                ):
                    x += z[key]
    return np.array(x, float)


def fit(x, y, penalty):
    """Standardize on calibration only. Responses [CE,ORIG] x [target,direct]."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (
        x.ndim != 2
        or not len(x)
        or y.shape != (len(x), 2, 2)
        or penalty <= 0
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("Bad calibration")
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-7] = 1.0
    z = (x - mu) / sd
    bias = y.mean(0)
    w = np.linalg.solve(
        z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - bias).reshape(len(y), 4)
    )
    return dict(mu=mu.tolist(), sd=sd.tolist(), bias=bias.tolist(), w=w.tolist())


def forecast(model, x):
    z = (np.asarray(x) - model["mu"]) / model["sd"]
    return np.clip((z @ model["w"]).reshape(-1, 2, 2) + model["bias"], -1, 1)


def choose(pred, tolerance=0.02, price=1.0, threshold=0.0):
    """Stop on nonpositive utility. Penalize predicted direct loss, no credit for gains."""
    pred = np.asarray(pred, float)
    if (
        pred.shape != (2, 2)
        or not np.isfinite(pred).all()
        or min(tolerance, price, threshold) < 0
    ):
        raise ValueError("Bad decision input")
    gain, protected = pred.T
    score = np.where(
        protected >= -tolerance, gain + price * np.minimum(protected, 0), -np.inf
    )
    return ACTIONS[int(score.argmax())] if score.max() > threshold else "stop"


def decide(controller, path, summary):
    x = features(path, summary, controller["mode"])
    pred = forecast(controller["model"], x)[0]
    return dict(action=choose(pred, **controller["rule"]), effects=pred.tolist())
