"""Paired source scoring. Only open test keys with all eight prediction bundles present."""

from pathlib import Path
import argparse, json
import numpy as np
from lock36 import RULES, SEEDS, ARCH, TASKS, load, read, digest, panel, selections
from origami.evolve import ReceiverPolicy
from origami.evolve.receiver import _pred, _apply


def clusters(rows, task):
    roots = list(range(len(rows)))

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    seen = {}
    for i, r in enumerate(rows):
        if task == "paths":
            continue
        lines = r["x"][0].splitlines()[: 1 if task == "sst2" else 2]
        for line in lines:
            text = " ".join(line.split(": ", 1)[1].casefold().split())
            if text in seen:
                roots[root(i)] = root(seen[text])
            seen[text] = i
    return np.unique([root(i) for i in range(len(rows))], return_inverse=True)[1]


def boot(matrix, group, rng):
    # Same source resamples across models, seeds and comparators.
    m = int(max(group) + 1)
    sizes = np.bincount(group)
    totals = np.zeros((m, matrix.shape[1]))
    np.add.at(totals, group, matrix)
    draws = []
    for _ in range(40):
        idx = rng.integers(m, size=(250, m))
        counts = np.bincount(
            (idx + np.arange(250)[:, None] * m).ravel(), minlength=250 * m
        ).reshape(250, m)
        draws.append((counts @ totals) / (counts @ sizes)[:, None])
    return np.vstack(draws)


def cell(root, arch, task, lock, rows, y):
    folder = root / arch / task / "evaluation"
    ev = read(folder / "eval.json")
    if (
        ev["seal"] != read(root / "seal.json")["sha"]
        or digest(folder / "scores.npz") != ev["scores"]
        or digest(root / "cases" / task / "inputs.json") != ev["inputs"]
        or len(ev["gold"]) != 96
    ):
        raise ValueError("Changed prediction data")
    c = len(ev["ids"])
    if len(rows) != len(y) or np.any(y < 0) or np.any(y >= c):
        raise ValueError("Bad targets")
    truth = np.stack([y, c - 1 - y], 1)

    def retained(key):
        got = ev["protected"][key]
        if [len(x) for x in got] != [len(x) for x in ev["gold"]]:
            raise ValueError("Broken audit")
        return np.array([a == b for a, b in zip(got, ev["gold"])])

    base = retained("base")
    methods = {k: [] for k in RULES}
    oracle = []
    with np.load(folder / "scores.npz", allow_pickle=False) as f:
        scores = dict(f)
    for seed in map(str, SEEDS):
        job = lock[seed]
        high = {}
        for rule, receipt in selections(job).items():
            r = receipt["choice"]
            key, form = ev["assignments"][seed][rule]
            if (
                key != ("base" if not r["updates"] else f'{seed}-{r["updates"]//8}')
                or form != r["form"]
                or r["lost"]
            ):
                raise ValueError("Misrouted state")
            name = f"{key}.{form}"
            z = scores[name]
            if z.shape != (len(y), 2, c):
                raise ValueError("Invalid score dimensions")
            if rule.startswith("best_"):
                pred = _pred(
                    _apply(
                        r["method"], z, np.array(receipt["inverse"]), receipt["weights"]
                    )
                )
                high[r["action"]] = float((pred == truth).mean())
                continue
            pred = ReceiverPolicy.predict(
                receipt, z, checkpoint=r["checkpoint"], form=form
            )
            credit = pred == truth
            stop = next(
                v for v in job["cost"] if v["epoch"] * 8 == receipt["updates_spent"]
            )
            old = retained(key)
            methods[rule].append(
                dict(
                    credit=credit,
                    action=r["action"],
                    step=r["updates"],
                    method=r["method"],
                    form=form,
                    answered=int((pred >= 0).sum()),
                    lost=int((base & ~old).sum()),
                    gained=int((old & ~base).sum()),
                    lost_by_skill=[int(g.sum()) for g in np.split(base & ~old, 3)],
                    updates=receipt["updates_spent"],
                    seconds=stop["seconds"],
                    positions=stop["positions"],
                    select=job["policies"][rule]["seconds"],
                    dev=r["items"] / 128,
                    read=ev["prefix"][form] + ev["clock"][name],
                    audit=ev["guard_setup"] + ev["guard_seconds"][key],
                )
            )
        oracle.append(high)
    data = {}
    items = {}
    for rule, results in methods.items():
        raw = np.stack([v["credit"] for v in results])
        arr = items[rule] = raw.mean(2)
        table = {k: [v[k] for v in results] for k in results[0] if k != "credit"}
        data[rule] = dict(
            item=float(arr.mean()),
            pair=float(raw.all(2).mean()),
            seeds=arr.mean(1).tolist(),
            both_count=raw.all(2).sum(1).tolist(),
            traces=table,
            veto=sum(int(v["lost"] > 0) for v in results),
        )
    for name, results in data.items():
        d = items["adaptive"] - items[name]
        results.update(
            delta_by_seed=d.mean(1).tolist(),
            better=int((d > 0).sum()),
            worse=int((d < 0).sum()),
        )
    ceiling = np.array([max(x.values()) for x in oracle])
    adaptive = items["adaptive"].mean(1)
    if np.any(adaptive > ceiling + 1e-12):
        raise ValueError("Oracle error")
    return dict(
        n=len(rows),
        old=int(base.sum()),
        methods=data,
        best=oracle,
        positions=ev["positions"],
        ceiling=float(ceiling.mean()),
        hits=int((adaptive == ceiling).sum()),
        eval_time=ev["seconds"],
        setup=ev["setup"],
        distinct=len(ev["protected"]),
    ), np.stack([items[k].mean(0) for k in RULES], 1)


def report(root):
    lock = load(root)
    if not all(
        (root / a / t / "evaluation/eval.json").exists() for a in ARCH for t in TASKS
    ):
        raise ValueError("Need all prediction dumps before scoring")
    rng = np.random.default_rng(36)
    cells = {}
    samples = []
    matrices = []
    for task in TASKS:
        rows = panel(root / "cases" / task, "inputs")
        y = np.array(panel(root / "cases" / task, "answers"))
        group = clusters(rows, task)
        points = []
        for arch in ARCH:
            rec, values = cell(root, arch, task, lock[arch][task], rows, y)
            cells[arch + "-" + task] = rec
            rec["groups"] = int(group.max() + 1)
            points.append(values)
        batch = boot(np.column_stack(points), group, rng)
        for arch, p, m in zip(ARCH, points, np.split(batch, len(ARCH), 1)):
            samples.append(m)
            matrices.append(p.mean(0))
            rec = cells[arch + "-" + task]
            for j, k in enumerate(RULES):
                rec["methods"][k]["interval"] = np.quantile(
                    m[:, 0] - m[:, j], [0.025, 0.975]
                ).tolist()
    x = np.mean(matrices, 0)
    draws = np.mean(samples, 0)
    summary = {}
    for j, k in enumerate(RULES):
        values = [v["methods"][k] for v in cells.values()]

        def mean(field):
            return float(np.mean([p["traces"][field] for p in values]))

        def total(field):
            return int(np.sum([p["traces"][field] for p in values]))

        choices = [c for v in values for c in v["traces"]["action"]]
        summary[k] = dict(
            item=float(x[j]),
            pair=float(np.mean([v["pair"] for v in values])),
            delta=float(x[0] - x[j]),
            interval=np.quantile(draws[:, 0] - draws[:, j], [0.025, 0.975]).tolist(),
            updates=total("updates"),
            positions=total("positions"),
            veto=sum(v["veto"] for v in values),
            lost=total("lost"),
            gained=total("gained"),
            seconds=mean("seconds"),
            select=mean("select"),
            read=mean("read"),
            audit=mean("audit"),
            actions={
                act: choices.count(act) for act in ("preserve", "calibrate", "train")
            },
        )
    for k in (
        "plain",
        "conventional",
        "interaction",
        "ungated",
        "shifted",
        "no_residual",
    ):
        if any(
            summary[k][u] != summary["adaptive"][u] for u in ["updates", "positions"]
        ):
            raise ValueError("Unmatched work")
    success = all(
        summary[k]["delta"] >= 0.02
        and summary[k]["interval"][0] > 0
        and summary[k]["veto"] >= summary["adaptive"]["veto"]
        for k in ("plain", "conventional", "interaction")
    )
    return dict(success=success, summary=summary, cells=cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(report(p.parse_args().root), allow_nan=False, indent=2))
