"""Audit crossed assignments. One independent outcome per world, never four."""

from data38 import read, write, sha, TASKS
from lock38 import MODELS, check
from origami.evolve.crossed import changes, gate_grid
from pathlib import Path
import argparse, numpy as np


def load(root, out, k, s):
    task = k.split("-")[1]
    path = root / "cases" / task
    m = read(root / "cases/manifest.json")
    for ext in (".truth", ".json"):
        if sha(path / (s + ext)) != m[task + "/" + s + ext]:
            raise ValueError("Labels changed")
    gold = read(path / (s + ".truth"))
    rows = read(path / (s + ".json"))
    if [i for i, _ in gold] != [v["id"] for v in rows] or any(
        x[1] == y[1] for x, y in zip(gold[::2], gold[1::2])
    ):
        raise ValueError("Wrong answers or order")
    with np.load(out / k / (s + ".npz"), allow_pickle=False) as data:
        if data["groups"].tolist() != [v["group"] for v in rows[::2]]:
            raise ValueError("Groups differ")
        pred = {n: data[n] for n in data.files if n != "groups"}
    return np.array([y for _, y in gold[::2]]), pred


def decide(root, out):
    digest = check(root, out)
    table = {}
    for a in MODELS:
        for task in TASKS:
            k = a + "-" + task
            r = read(out / k / "choice.json")
            ordinary = dict(
                r, selected="ordinary", search=dict(ordinary=dict(best=r["ordinary"]))
            )
            table[k] = {}
            for name, record in [("proposal", r), ("ordinary", ordinary)]:
                panels = []
                for s in ("verify", "protect"):
                    y, pred = load(root, out, k, s)
                    panels.append(changes(y, pred["raw"], pred[name]))
                table[k][name] = gate_grid(record, *panels)
    return dict(seal=digest, table=table)


def audit(root, out, gates):
    if gates != decide(root, out):
        raise ValueError("Gates changed")
    rng = np.random.default_rng(3811)
    cells = {}
    tasks = {}
    boot = []
    rates = []

    def ci(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    def describe(r, b):
        metrics = {
            k: dict(accuracy=float(r[j]), ci=ci(b[:, j])) for j, k in enumerate(names)
        }
        effects = {}
        for l, m in [
            ("proposal", "raw"),
            ("proposal", "ordinary"),
            ("proposal", "static"),
            ("proposal", "text"),
            ("contrast", "shared"),
            ("gated", "raw"),
            ("gated", "ordinary_gated"),
            ("raw", "two"),
        ]:
            u, v = names.index(l), names.index(m)
            effects[l + "-" + m] = dict(
                delta=float(r[u] - r[v]), ci=ci(b[:, u] - b[:, v])
            )
        return dict(
            metrics=metrics,
            effects=effects,
            recovered=metrics["proposal"]["accuracy"] >= 0.6
            and metrics["proposal"]["ci"][0] > 0.5,
        )

    for task in TASKS:
        block = []
        for a in MODELS:
            k = a + "-" + task
            gate = gates["table"][k]
            y, pred = load(root, out, k, "test")
            for n, m in [("proposal", "gated"), ("ordinary", "ordinary_gated")]:
                pred[m] = pred[n] if gate[n]["accepted"] else pred["raw"]
            names = sorted(pred)
            block.append(np.stack([y == pred[m] for m in names], axis=1))
            r = read(out / k / "choice.json")
            cells[k] = dict(
                metrics={
                    m: dict(**changes(y, pred["raw"], v), ties=int((v < 0).sum()))
                    for m, v in pred.items()
                },
                gate=gate,
                recipe=r["recipe"],
                ordinary=r["ordinary"]["recipe"],
                text=r["text"]["best"]["recipe"],
                bytes=r["bytes"],
            )
        mean = np.mean(block, axis=0)
        n = len(mean)
        b = rng.multinomial(n, np.full(n, 1 / n), size=10000) @ mean / n
        rates.append(mean.mean(0))
        boot.append(b)
        tasks[task] = describe(rates[-1], b)
    return dict(
        seal=gates["seal"],
        summary=describe(np.mean(rates, 0), np.mean(boot, 0)),
        tasks=tasks,
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "gates"):
        p.add_argument(name, type=Path)
    p.add_argument("--audit", type=Path)
    a = p.parse_args()
    if a.audit:
        write(a.audit, audit(a.root, a.out, read(a.gates)))
    else:
        write(a.gates, decide(a.root, a.out))
