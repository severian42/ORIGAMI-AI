"""One-way evaluation. Never imported by training."""

from pathlib import Path
import argparse, json
from collections import Counter
import numpy as np
from run import load, orders, MODES
from desk import TASKS, save
from origami.nexus.experience import feature, key
from origami.nexus.model import file_hash


def interval(values):
    sample = (
        np.random.default_rng(110)
        .choice(values, (10000, len(values)), replace=True)
        .mean(1)
    )
    return [float(x) for x in np.quantile(sample, [0.025, 0.975])]


def summary(hits, free, baseline):
    # order, lesson, pair, side. The first 160 pairs are arranged in curriculum-independent order.
    idx = np.array([[TASKS.index(t) for t in o] for o in orders()])
    per = np.zeros((20, 10, 16, 2), bool)
    regress = ever = 0
    for i, row in enumerate(idx):
        for j, t in enumerate(row):
            group = slice(16 * t, 16 * t + 16)
            per[i, j] = hits[i, j, group]
            if j < 9:
                old = hits[i, j:, group]
                regress += int((old[:-1] & ~old[1:]).sum())
                ever += int((per[i, j] & ~old.all(0)).sum())
    acquired = per.all(-1).sum(2)
    final = hits[:, -1]

    def region(s):
        a, b = baseline[s], final[:, s]
        return dict(
            pairs=int(b.all(-1).sum()),
            correct=int(b.sum()),
            fixes=int((b & ~a).sum()),
            losses=int((a & ~b).sum()),
            free=int(free[:, -1, s].sum()),
            total=b.size // 2,
        )

    return dict(
        arrival_pairs=int(acquired.sum()),
        arrival_correct=int(per.sum()),
        arrival_total=3200,
        new_early=int(acquired[:, :5].sum()),
        new_late=int(acquired[:, 5:].sum()),
        old_transitions_lost=regress,
        arrival_answers_ever_lost=ever,
        desk=region(slice(160)),
        transfer=region(slice(160, 184)),
        clinc=region(slice(184, None)),
        arrival_by_order=acquired.tolist(),
        by_skill={
            t: dict(
                arrival=int(acquired[idx == k].sum()),
                **region(slice(16 * k, 16 * k + 16)),
            )
            for k, t in enumerate(TASKS)
        },
    )


def contrasts(stats):
    order = np.array(list(orders()))
    out = {}
    for name in ("fresh", "reset", "restart", "fixed", "plain", "full"):
        diff = (
            np.array(stats["adaptive"]["arrival_by_order"])
            - np.array(stats[name]["arrival_by_order"])
        ) / 16
        means = [float(diff[:, 5:][order[:, 5:] == t].mean()) for t in TASKS]
        e, l = diff[:, :5].mean(), diff[:, 5:].mean()
        directions = [float(diff[:10, 5:].mean()), float(diff[10:, 5:].mean())]
        ci = interval(means)
        out[name] = dict(
            early=float(e),
            late=float(l),
            ci=ci,
            directions=directions,
            passes=bool(l >= 0.05 and l > e and ci[0] > 0 and min(directions) > 0),
        )
    return out


def score(root, out):
    locked = json.loads((out / "decisions.lock").read_text())
    for name in ("decisions.json", "states.npy", "features.npz", "private.json"):
        p = (out if name == "features.npz" else out / "fit") / name
        if file_hash(p) != locked[name]:
            raise ValueError("Unsealed fit")
    groups, read, info = load(root, out, "test.json")
    old = json.loads((root / "training.json").read_text())
    if {r["group"] for r in old} & {r["group"] for r in groups} or len(
        {key(c["prompt"]) for r in groups + old for c in r["cases"]}
    ) != 1232:
        raise ValueError("Test overlap")
    if [r["skill"] for r in groups] != [k for k in TASKS for _ in range(16)] + [
        "transfer"
    ] * 24 + [f"intent{i}" for i in range(4) for _ in range(20)]:
        raise ValueError("Unexpected scoring order")
    all_cases = [c for g in groups for c in g["cases"]]
    truth = np.array([c["answer"] == "yes" for c in all_cases])
    x, s, other = map(np.stack, zip(*(feature(read(c["prompt"])) for c in all_cases)))
    states = np.load(out / "fit/states.npy", allow_pickle=False)

    def measure(delta):
        a, b = s[:, 0] - delta / 2, s[:, 1] + delta / 2
        if not np.isfinite(delta).all():
            raise ValueError("Check ties or invalid scores")
        good = np.where(truth, b > a, a > b)
        return (
            (b - a),
            good.reshape(20, 10, -1, 2),
            (good & (np.maximum(a, b) > other)).reshape(20, 10, -1, 2),
        )

    base = np.broadcast_to(np.zeros(528), (20, 10, 528))
    decisions = json.loads((out / "fit/decisions.json").read_text())
    stats = {}
    margins = {}
    for m, mode in enumerate(("frozen", *MODES)):
        delta = base if m == 0 else states[:, :, m - 1] @ x.T
        signed, hits, free = measure(delta)
        margins[mode] = signed
        if m == 0:
            baseline = hits[0, 0].copy()
        record = summary(hits, free, baseline)
        if m:
            logs = [d["logs"][mode] for d in decisions]
            record["reasons"] = dict(Counter(log["reason"] for log in logs))
            record["cost"] = {
                k: sum(e[k] for e in logs)
                for k in ("reviews", "rows", "solves", "seconds")
            }
            record["promotions"] = [
                sum(log["decision"] == "consolidate" for log in logs[i : i + 10])
                for i in range(0, 200, 10)
            ]
        stats[mode] = record
    compare = contrasts(stats)
    a, b = stats["adaptive"], stats["frozen"]
    passed = (
        all(compare[k]["passes"] for k in ("fresh", "reset"))
        and not a["old_transitions_lost"]
        and a["transfer"]["pairs"] > b["transfer"]["pairs"]
        and a["clinc"]["correct"] >= b["clinc"]["correct"]
    )
    with np.load(out / "features.npz", allow_pickle=False) as d:
        runs = json.loads(d["runs"].item())
    result = dict(
        compounding=passed,
        comparisons=compare,
        arms=stats,
        capture=runs,
        features=x.shape[1],
        model=info["model"],
        versions=info["versions"],
    )
    save(out / "result.json", result)
    np.savez(out / "predictions.npz", **margins)
    print(passed)
    for name, d in stats.items():
        print(
            name,
            d["arrival_pairs"],
            d["new_late"],
            d["old_transitions_lost"],
            *[d[k]["pairs"] for k in ("desk", "transfer", "clinc")],
            d.get("reasons"),
        )
    print(compare["reset"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    score(a.root, a.out)
