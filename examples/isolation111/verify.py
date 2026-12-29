"""Independent scalar sweep, primal stationarity and row-by-row decision audit."""

import argparse
from pathlib import Path
import numpy as np
from data import load, write, old, read_bank, paired, verify_file, MODELS


def check(ok):
    if not ok:
        raise AssertionError("Evidence check failed")


def sweep(y, base, full):
    # Check all distinct open cells and both endpoints. Interior ties
    # cannot improve either adjacent cell under strict binary scoring.
    good = (base * y <= 0) & (full * y > 0)
    bad = (base * y > 0) & (full * y <= 0)
    cuts = np.unique(np.r_[0.0, base[good | bad] / (base - full)[good | bad], 1.0])
    doses = np.r_[0.0, (cuts[1:] + cuts[:-1]) / 2, 1.0]
    hit = (base[:, None] * (1 - doses) + full[:, None] * doses) * y[:, None] > 0
    safe = np.all(hit[base * y > 0], axis=0)
    best = int(np.max(hit[good][:, safe].sum(0)))
    return dict(
        max_safe=best, fixes=int(good.sum()), risks=int(bad.sum()), cells=len(cuts) - 1
    )


def kkt(records, w, policy, metric):
    # Recover nonnegative multipliers from the primal geometry. No dual code.
    x = np.vstack([p.x for p in records])
    base = np.concatenate([p.base for p in records])
    sign = np.concatenate([p.sign for p in records])
    before = base * sign > 0
    after = (base + x @ w) * sign > 0
    ix = before != after
    side = np.where(before[ix], -1.0, 1.0)
    v = np.asarray(policy["direction"])
    mu = x.mean(0)
    z = policy["offset"] + mu @ v - 0.5
    g = v
    if metric != "plain":
        right = x[1::2]
        if metric == "shuffle":
            right = np.roll(right, 1, axis=0)
        delta = right - x[::2]
        delta /= np.maximum(np.linalg.norm(delta, axis=1)[:, None], 1e-8)
        g = v - 4 * delta.T @ np.linalg.solve(
            5 * delta @ delta.T + 0.1 * np.eye(len(delta)), delta @ v
        )
    a = np.column_stack([np.ones(ix.sum()), x[ix] - mu]) * side[:, None]
    rhs = side * (-0.8 * base[ix] / (x[ix] @ w) + 0.2 * after[ix] - 0.5)
    slack = a @ np.r_[z, v] - rhs
    binding = a[np.abs(slack) < 1e-7]
    gradient = np.r_[z, g]
    multipliers = np.linalg.lstsq(binding.T, gradient, rcond=None)[0]
    residual = float(
        max(
            np.linalg.norm(gradient - binding.T @ multipliers),
            -multipliers.min(initial=0),
            -slack.min(),
        )
    )
    check(residual < 1e-6)
    return residual


def review(source, policies, results, out):
    checkfile = load(results / "results.lock")
    verify_file(results / "metrics.json", checkfile)
    metrics = load(results / "metrics.json")
    report = {}
    for name in MODELS:
        rows, w, _ = old(source, name)
        verify_file(policies / (name + ".json"), load(policies / "fit.lock"))
        fit = load(policies / (name + ".json"))
        verify_file(source / "training.json", load(source / "inputs.lock"))
        gates = paired(
            [
                g
                for g in load(source / "training.json")
                if g["role"] in ("protect", "check")
            ],
            read_bank(source / name / "features.npz")[0],
        )
        verify_file(results / (name + ".npz"), checkfile)
        checks = report[name] = dict(scalar={}, primal={})
        with np.load(results / (name + ".npz"), allow_pickle=False) as raw:
            parts = []
            for key in ("history", "changed", "novel", "intent"):
                truth = raw[key + "_truth"]
                base = raw["proposals_" + key + "_frozen"]
                full = raw["proposals_" + key + "_original"]
                parts.append((truth, base, full))
                checks["scalar"][key] = sweep(truth, base, full)
                for v in (
                    ("proposals", "guarded", "prior", "heldout")
                    if key == "history"
                    else ("proposals", "guarded")
                ):
                    for k, expected in metrics[name][v][key].items():
                        m = raw[v + "_" + key + "_" + k]
                        check(
                            np.all(
                                (np.minimum(base, full) - 1e-10 <= m)
                                & (m <= np.maximum(base, full) + 1e-10)
                            )
                        )
                        old_ok = np.sign(base) == truth
                        new_ok = np.sign(m) == truth
                        counts = dict(
                            fix=int(sum(new_ok & ~old_ok)),
                            loss=int(sum(old_ok & ~new_ok)),
                            pairs=int(sum(new_ok[::2] & new_ok[1::2])),
                            correct=int(sum(new_ok)),
                            ties=int(sum(m == 0)),
                        )
                        check(all(expected[s] == t for s, t in counts.items()))
            for title, start in [("new_tasks", 2), ("all_fresh", 1), ("all", 0)]:
                checks["scalar"][title] = sweep(
                    *(
                        np.concatenate(items)
                        for items in zip(*parts[start:], strict=True)
                    )
                )
        for v, records in [("proposals", rows), ("guarded", rows + gates)]:
            for key in ("primary", "paired", "plain", "shuffle"):
                entry = fit[v][key]
                if entry["policy"]["method"] == "conditional":
                    checks["primal"][v + "_" + key] = kkt(
                        records, w, entry["policy"], entry["receipt"]["metric"]
                    )
        print(
            name,
            checks["scalar"],
            "max stationarity residual",
            max(checks["primal"].values()),
        )
    write(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "policies", "results", "out"):
        p.add_argument(k, type=Path)
    review(**vars(p.parse_args()))
