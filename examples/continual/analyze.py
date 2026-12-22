"""Paired grouped uncertainty with independent task strata. No per-seed pseudo-replicates."""

from pathlib import Path
import sys, json, numpy as np
from origami.learning.core import signed, metrics
from origami.benchmark.panel import rows, keys, prepare_panel


def groups(task, records):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, r in enumerate(records):
        for k in keys(task, r):
            parent[find(i)] = find(seen.setdefault(k, i))
    return np.unique([find(i) for i in range(len(records))], return_inverse=True)[1]


def analyze(root):
    lock = json.loads(Path("lock.json").read_text())
    tasks = lock["orders"][0]
    records = {t: rows(root, t, True) for t in tasks}
    labels = {
        t: 1.0 - 2 * np.array([x["label"] for x in r]) for t, r in records.items()
    }
    clusters = {t: groups(t, r) for t, r in records.items()}
    out = {}
    final = {}
    for mode in [*lock["chosen"], "uniform_bias", "matched", "open"]:
        stats = []
        scores = {t: [] for t in tasks}
        for j, order in enumerate(lock["orders"]):
            for seed in lock["seeds"]:
                path = Path("runs") / f"{mode}-{j}-{seed}"
                rec = json.loads(path.with_suffix(".json").read_text())
                assert rec["order"] == order and rec["seed"] == seed
                with np.load(path.with_suffix(".npz")) as pred:
                    prior = []
                    measurement = []
                    for index, t in enumerate(order, 1):
                        y = labels[t]
                        z = pred[t]
                        ok = np.stack([signed(x, y) > 0 for x in z])
                        accuracy = ok.mean((1, 2))
                        scores[t].append(ok[-1].mean(1))
                        measurement.append(
                            dict(
                                **metrics(z[-1], y),
                                initial=accuracy[0],
                                acquisition=accuracy[index] - accuracy[0],
                                local_gain=accuracy[index] - accuracy[index - 1],
                            )
                        )
                        if index == 4:
                            continue
                        a = accuracy[index:]
                        worst = float((np.maximum.accumulate(a) - a).max())
                        prior.append(
                            dict(
                                signed_loss=a[0] - a[-1],
                                forgetting=a.max() - a[-1],
                                worst=worst,
                                lost=int((ok[index] & ~ok[-1]).sum()),
                                gained=int((~ok[index] & ok[-1]).sum()),
                                events=int(worst >= 0.1 - 1e-12),
                            )
                        )
                    row = {
                        k: float(np.mean([v[k] for v in measurement]))
                        for k in measurement[0]
                        if k != "items"
                    }
                    for k in prior[0]:
                        op = (
                            max
                            if k == "worst"
                            else sum if k in ("lost", "gained", "events") else np.mean
                        )
                        row[k] = float(
                            op(v[k] for v in prior)
                            if op != np.mean
                            else op([v[k] for v in prior])
                        )
                    row.update(
                        seconds=rec["seconds"],
                        scoring=rec["scoring"],
                        blocked=sum(not step["selected"] for step in rec["history"]),
                        order=j,
                        seed=seed,
                    )
                    stats.append(row)
        final[mode] = {t: np.mean(scores[t], axis=0) for t in tasks}
        means = {
            k: float(np.mean([r[k] for r in stats]))
            for k in stats[0]
            if k not in ("seed", "order")
        }
        means.update(
            skills={t: float(v.mean()) for t, v in final[mode].items()},
            worst=max(x["worst"] for x in stats),
            events=int(sum(x["events"] for x in stats)),
            affected=sum(x["events"] > 0 for x in stats),
            by_order=[
                float(np.mean([x["accuracy"] for x in stats if x["order"] == j]))
                for j in range(8)
            ],
        )
        out[mode] = means
        Path(f"summary-{mode}.json").write_text(json.dumps(stats))
    final["frozen"] = {}
    base = {}
    with np.load("runs/adaptive-0-42.npz") as d:
        for t in tasks:
            final["frozen"][t] = (signed(d[t][0], labels[t]) > 0).mean(1)
            base[t] = metrics(d[t][0], labels[t])
    arms = list(final)
    draws = np.zeros((5000, len(arms)))
    rng = np.random.default_rng(1452)
    for t, g in clusters.items():
        size = np.bincount(g)
        diffs = np.stack(
            [np.bincount(g, weights=final["adaptive"][t] - final[a][t]) for a in arms],
            axis=1,
        )
        for i in range(0, 5000, 100):
            ix = rng.integers(len(size), size=(100, len(size)))
            draws[i : i + 100] += (
                diffs[ix].sum(1) / size[ix].sum(1)[:, None] / len(tasks)
            )
    for j, a in enumerate(arms):
        gap = float(
            np.mean([(final["adaptive"][t] - final[a][t]).mean() for t in tasks])
        )
        interval = np.quantile(draws[:, j], [0.025, 0.975]).tolist()
        if a == "frozen":
            out[a] = {
                k: float(np.mean([r[k] for r in base.values()]))
                for k in base[tasks[0]]
                if k != "items"
            }
            out[a]["skills"] = {t: v["accuracy"] for t, v in base.items()}
        out[a].update(gap=gap, interval=interval)
        print(
            a,
            *[
                round(100 * out[a].get(k, 0), 2)
                for k in ("accuracy", "acquisition", "forgetting", "worst")
            ],
            out[a].get("events"),
            round(out[a].get("seconds", 0), 4),
            np.round(np.array(interval) * 100, 2),
        )
    # Same grouped draws for matched diagnostic differences and default vs base.
    effects = {}
    for name, left, right in [
        ("guard", "sequential", "open"),
        ("default", "distill", "frozen"),
        ("priority", "uniform_bias", "matched"),
    ]:
        contrast = draws[:, arms.index(right)] - draws[:, arms.index(left)]
        effects[name] = dict(
            left=left,
            right=right,
            delta=out[left]["accuracy"] - out[right]["accuracy"],
            interval=np.quantile(contrast, [0.025, 0.975]).tolist(),
        )
    result = dict(
        comparisons=effects,
        strata={t: len(set(g)) for t, g in clusters.items()},
        results=out,
    )
    Path("summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    analyze(
        prepare_panel(
            Path(sys.argv[1]), backbone="small" if "--small" in sys.argv else "model"
        )
    )
