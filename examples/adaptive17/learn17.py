"""Fit from recorded development measurements. No test labels or model calls."""

import sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from origami.evolve.adaptive_verify import (
    _fit,
    _prepare,
    _sample,
    _estimate,
    _choose,
    _cutoff,
    _learn,
    _sigmoid,
    _N,
    _NAMES,
    _new,
    _load_route,
    _design,
)
from origami.evolve.intrinsic_verify import (
    _restriction,
    _observation_key,
    _views,
    _core,
    _scores,
    _vote,
)
from origami.evolve.nexus import _atomic, _read, digest


def join(rows, bank, *, old=False):
    if bank["inputs"] != digest(rows if old else [r["prompt"] for r in rows]):
        raise ArithmeticError("Input mismatch")
    for u, r in zip(rows, bank["rows"], strict=True):
        p = u["prompt"]
        v = _views(p)
        core = _core(p)
        if (
            digest(p) != r["prompt"]
            or _observation_key(v) != r["view"]
            or (r["short"] and r["short"]["view"])
            != (_observation_key(_views(core)) if core else None)
        ):
            raise ArithmeticError("Incorrect prompt/measurement pairing")
        yield u, r


def samples(root, prev, key, pilot=False):
    a = _read(prev / "challenge.json")["rows"]
    b = _read(root / "extra.json")["rows"]
    older = _read(prev / (key + "-evaluation.json"))
    extra = _read(root / (key + "-extra-bank.json"))
    cfg = _read(prev / (key + "-policy.json"))
    if extra["state"] != older["state"] or extra["state"] != cfg["state"]:
        raise ValueError("Different checkpoint")
    raw = {}
    parts = {"fit": [], "guard": []}
    pairs = list(join(a, older, old=True)) + list(join(b, extra))
    if pilot:
        bank = _read(root / (key + "-pilot-bank.json"))
        if bank["state"] != extra["state"]:
            raise ValueError("Incompatible pilot")
        pairs += list(join(_read(root / "pilot.json")["rows"], bank))
    for u, r in pairs:
        if u["answer"] is None or u["task"] == "position":
            continue
        if "family" in u:
            group = ("external" if u["task"] == "external" else "role") + str(
                u["family"]
            )
        else:
            group = u["case"]
        split = "guard" if int(digest(group)[:8], 16) % 3 == 0 else "fit"
        parts[split].append(dict(group=group, prompt=u["prompt"], answer=u["answer"]))
        raw[u["prompt"]] = r
    out, views = _prepare(**parts)
    rows = []
    cached = {}
    for p, y, g, split in out:
        z = _sample(p, raw[p])
        rows.append((z, y, g, split))
        cached[id(z)] = (p, raw[p])
    return rows, views, extra["state"], cfg, cached


def pooled(t):
    return np.r_[t["v"], t["d"]]


def options(t, params):
    b = t["base"]
    if not b:
        return {}
    v = t["v"]
    a = t["d"]
    c = t["c"]
    out = {}
    for kind in ("stack", "confidence", "surface"):
        x = {
            "stack": pooled(t),
            "confidence": np.r_[1.0, c[0], b * a[0]],
            "surface": np.r_[v[4:], a[:2]],
        }[kind]
        out[kind] = float(
            _sigmoid(x @ np.array(params[kind]) * (1 if kind == "confidence" else -b))
        )
    out["vote"] = float((v * b < 0).sum() / _N)
    for k, val in zip(_NAMES, v):
        out["fixed_" + k] = float(-val * b)
    h = _estimate(t, params["full"])
    out["one_source"] = _choose(t, h, cross=False)[1]
    out["global"] = _choose(t, np.array(params["global"]))[1]
    out["strength"] = _choose(
        t, _sigmoid(np.sum(_design(t)[:, :2] * np.array(params["strength"]), axis=1))
    )[1]
    out["adaptive"] = _choose(t, h)[1]
    return out


def controls(rows, cfg, cached, prior):
    fit = [(t, y, g) for t, y, g, s in rows if s == "fit"]
    dev = [(t, y, g) for t, y, g, s in rows if s == "guard"]
    cnt = Counter(g for t, y, g in fit)
    w = np.array([1 / cnt[g] for _, _, g in fit])
    y = np.array([y for t, y, g in fit])
    b = np.array([t["base"] for t, _, _ in fit])
    good = b != 0
    params = dict(full=cfg["beta"])
    params["stack"] = _learn(
        np.stack([pooled(t) for t, _, _ in fit]), (y > 0).astype(float), w
    ).tolist()
    params["surface"] = _learn(
        np.stack([np.r_[t["v"][4:], t["d"][:2]] for t, _, _ in fit]),
        (y > 0).astype(float),
        w,
    ).tolist()
    params["confidence"] = _learn(
        np.stack([np.r_[1.0, t["c"][0], t["base"] * t["d"][0]] for t, _, _ in fit])[
            good
        ],
        (y != b)[good],
        w[good],
    ).tolist()
    f = np.stack([_design(t) for t, _, _ in fit])
    v = np.stack([t["v"] for t, _, _ in fit])
    params["global"] = []
    params["strength"] = []
    for j in range(_N):
        ok = v[:, j] != 0
        gold = v[ok, j] * y[ok] > 0
        params["global"].append(float((w[ok] @ gold + 1) / (w[ok].sum() + 2)))
        params["strength"].append(_learn(f[ok, j, :2], gold, w[ok]).tolist())
    params["cuts"] = {}
    scores = {}
    for t, gold, g in dev:
        for k, s in options(t, params).items():
            scores.setdefault(k, []).append((s, t["base"] != gold, g))
    for k, records in scores.items():
        if k.startswith("fixed_") or k in {"confidence", "vote", "stack", "surface"}:
            # Also let simple controls challenge from low absolute confidence.
            floor = 0.0 if k.startswith("fixed_") or k == "confidence" else 0.5
            lim = max([floor] + [s for s, y, g in records if not y])
            support = {g for s, y, g in records if y and s > lim}
            cut = lim if len(support) >= 2 else 1.0
        else:
            cut, _ = _cutoff(records)
        params["cuts"][k] = cut
    if params["cuts"]["adaptive"] != cfg["threshold"]:
        raise ArithmeticError("Adaptive cutoff mismatch")

    def merit(k):
        return len({g for s, y, g in scores[k] if y and s > params["cuts"][k]}), sum(
            s > params["cuts"][k] and y for s, y, g in scores[k]
        )

    params["single"] = max((k for k in scores if k.startswith("fixed_")), key=merit)
    params["selection"] = {k: merit(k) for k in scores}
    return params


def freeze(root, prev, key, save=False, pilot=False):
    start = time.monotonic()
    rows, views, state, prior, cached = samples(root, prev, key, pilot)
    if pilot:
        key += "-warm"
    cfg = _fit(rows, state, views)
    params = controls(rows, cfg, cached, prior)
    print(
        key,
        {
            k: cfg[k]
            for k in (
                "fit_groups",
                "guard_groups",
                "threshold",
                "guard_support",
                "records",
            )
        },
    )
    print(
        "best fixed",
        params["single"],
        {
            k: v
            for k, v in params["selection"].items()
            if not k.startswith("fixed_") or v[0]
        },
    )
    if save:
        for name, x in [
            ("adaptive", cfg),
            (
                "controls",
                dict(params=params, prior=prior, elapsed=time.monotonic() - start),
            ),
        ]:
            path = root / f"{key}-{name}.json"
            if path.exists():
                raise FileExistsError(path)
            _atomic(path, x)
        check = _load_route(root / f"{key}-adaptive.json", state)
        for u in _read(root / "test.json")["rows"]:
            _new(check, u["prompt"])
    return rows, cfg, params


if __name__ == "__main__":
    freeze(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        "--lock" in sys.argv,
        "--pilot" in sys.argv,
    )
