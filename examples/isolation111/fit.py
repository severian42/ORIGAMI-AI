"""Development only. Lock all candidate policies before evaluation."""

import argparse, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from data import load, old, read_bank, paired, write, MODELS, verify_file
from origami.nexus.model import file_hash
from origami.nexus.isolation import Isolation, isolate, panel, effects


def linear_features(b, d):
    return np.column_stack((np.ones(len(d)), b, d, np.abs(b), np.abs(d), np.abs(b + d)))


def train(records, w):
    x, b, y, d = panel(records, w)
    good, bad = effects(b, y, d)
    conflict = good | bad
    a = np.divide(-b, d, out=np.zeros_like(d), where=conflict)
    hi = a[bad].min() if bad.any() else 1.0
    safe = hi * (1.0 - 1e-6) if bad.any() else 1.0
    breaks = np.unique(np.r_[0, a[conflict], 1])
    levels = np.r_[0, (breaks[:-1] + breaks[1:]) / 2, 1]

    def value(t):
        correct = (b + t * d) * y > 0
        fail = int((bad & ~correct).sum())
        return int((good & correct).sum()) - 2 * fail, -fail, -float(t)

    best = max(levels, key=value)
    results = {
        k: dict(policy=asdict(Isolation("scalar", float(t))))
        for k, t in dict(
            frozen=0.0, original=1.0, half=0.5, safe=safe, utility=best
        ).items()
    }
    for k, m, force in [
        ("primary", "paired", False),
        ("paired", "paired", True),
        ("plain", "plain", True),
        ("shuffle", "shuffle", True),
    ]:
        t = time.perf_counter()
        plan, report = isolate(records, w, metric=m, force=force)
        results[k] = dict(
            policy=asdict(plan), receipt=report, fit_seconds=time.perf_counter() - t
        )
    design = linear_features(b, d)[conflict]
    coef = np.linalg.solve(
        design.T @ design + 0.1 * np.eye(design.shape[1]),
        design.T @ np.where(good[conflict], 1.0, -1.0),
    )
    results["confidence"] = dict(coef=coef.tolist())
    results["neighbors"] = dict(
        points=x[conflict].tolist(), labels=good[conflict].tolist()
    )
    return results


def strength(arm, x, b, d):
    if "policy" in arm:
        return Isolation(**arm["policy"]).strength(x)
    if "coef" in arm:
        return (linear_features(b, d) @ arm["coef"] > 0).astype(float)
    if not arm["points"]:
        return np.zeros(len(x))
    near = np.argsort(-(x @ np.asarray(arm["points"]).T), kind="stable")[:, :5]
    return (np.mean(np.asarray(arm["labels"])[near], axis=1) > 0.5).astype(float)


def policies(source, dest):
    dest.mkdir(mode=0o700)
    training = source / "training.json"
    verify_file(training, load(source / "inputs.lock"))
    for name in MODELS:
        t = time.perf_counter()
        rows, w, identity = old(source, name)
        candidates = train(rows, w)
        ledger = source / name / "fit/private.json"
        payload = load(ledger)
        data, info = read_bank(source / name / "features.npz")
        dev = paired([g for g in load(training) if g["role"] == "dev"], data)
        gates = paired(
            [g for g in load(training) if g["role"] in ("protect", "check")], data
        )
        x, b, y, d = panel(gates, w)
        prev = (b + d) * y > 0
        for c in candidates.values():
            c["old_lost"] = int(
                (prev & ((b + strength(c, x, b, d) * d) * y <= 0)).sum()
            )
        guarded = train(rows + gates, w)
        for c in guarded.values():
            c["old_lost"] = int(
                (prev & ((b + strength(c, x, b, d) * d) * y <= 0)).sum()
            )
        prior = train(dev, w)
        x, b, y, d = panel(rows, w)
        folds = {}
        tmp = {k: np.zeros(len(b)) for k in candidates}
        for k in sorted({p.skill for p in rows}):
            fit = train([p for p in rows if p.skill != k], w)
            mask = np.repeat([p.skill == k for p in rows], 2)
            for z, c in fit.items():
                tmp[z][mask] = strength(c, x[mask], b[mask], d[mask])
            folds[k] = fit["primary"]["receipt"]
        if name == "inkling":
            ink = candidates["primary"]["policy"]
            if ink["method"] != "scalar":
                raise AssertionError("No scalar")
        candidates["inkling_scalar"] = dict(policy=ink)
        result = dict(
            model=identity,
            panel=file_hash(source / "extra/challenge.json"),
            guarded=guarded,
            ledger=payload["events"][-1]["id"],
            proposals=candidates,
            order=[r.group for r in rows],
            folds=folds,
            heldout={k: v.tolist() for k, v in tmp.items()},
            prior={k: strength(c, x, b, d).tolist() for k, c in prior.items()},
            seconds=time.perf_counter() - t,
        )
        write(dest / (name + ".json"), result)
        print(
            name,
            candidates["primary"]["receipt"],
            "prior losses",
            candidates["primary"]["old_lost"],
        )
    write(dest / "fit.lock", {p.name: file_hash(p) for p in dest.glob("*.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    policies(args.source, args.out)
