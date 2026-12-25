"""Independent verification stage, then final challenge. Use only locked predictions."""

import argparse, numpy as np
from pathlib import Path
from data38 import sha, read, write, TASKS
from lock38 import MODELS, check
from origami.evolve.contextual import _gate, _compare, _key


def load(root, out, a, t, s):
    d = root / "cases"
    manifest = read(d / "manifest.json")
    for ext in (".truth", ".json"):
        if sha(d / t / (s + ext)) != manifest[t + "/" + s + ext]:
            raise ValueError("Changed rows")
    truth = read(d / t / (s + ".truth"))
    rows = read(d / t / (s + ".json"))
    with np.load(out / (a + "-" + t) / (s + ".npz"), allow_pickle=False) as data:
        if (
            data["ids"].tolist() != [r[0] for r in truth]
            or [r["id"] for r in rows] != data["ids"].tolist()
        ):
            raise ValueError("ID mismatch")
        pred = {k: data[k] for k in data.files if k != "ids"}
    groups = [r["group"] for r in rows]
    if groups[::2] != groups[1::2] or len(set(groups)) * 2 != len(groups):
        raise ValueError("Expected two crossed queries per group")
    y = np.array([r[1] for r in truth])
    return np.stack([y, 1 - y], 1).reshape(-1), groups, pred


def decisions(root, out):
    digest = check(root, out)
    table = {}
    for a in MODELS:
        for t in TASKS:
            k = a + "-" + t
            choice = read(out / k / "choice.json")
            challenger = max(
                (
                    choice["search"]["ordinary"]["best"],
                    choice["controls"]["extra"]["best"],
                ),
                key=_key,
            )
            comparison = dict(
                choice, selected="ordinary", search={"ordinary": {"best": challenger}}
            )
            v, p = [load(root, out, a, t, s) for s in ("verify", "protect")]

            def compare(panel, m):
                y, g, pred = panel
                return _compare(y, pred["incumbent"], pred[m], g)

            table[k] = {
                m: _gate(spec, compare(v, m), compare(p, m))
                for m, spec in (("context", choice), ("ordinary", comparison))
            }
    return dict(seal=digest, table=table)


def audit(root, out, gates):
    if gates != decisions(root, out):
        raise ValueError("Decisions changed")
    cells = {}
    tasks = {}
    rng = np.random.default_rng(3801)
    boot = []

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    def describe(x, draws):
        stats = {
            m: dict(
                pair=float(x[0, j]),
                item=float(x[1, j]),
                world=float(x[2, j]),
                ci=interval(draws[:, j]),
            )
            for j, m in enumerate(names)
        }
        effects = {}
        for l, r in [
            ("context", "ordinary"),
            ("context", "static"),
            ("context", "text"),
            ("context", "incumbent"),
            ("context", "simple"),
            ("context", "wrong_address"),
            ("context", "shuffled"),
            ("paired", "same_ridge"),
            ("paired", "wrong_pairs"),
            ("gated", "incumbent"),
            ("gated", "ordinary_gated"),
        ]:
            j = names.index(l)
            b = names.index(r)
            value = stats[l]["pair"] - stats[r]["pair"]
            bounds = interval(draws[:, j] - draws[:, b])
            effects[l + "-" + r] = dict(
                delta=value, ci=bounds, win=bool(value >= 0.02 and bounds[0] > 0)
            )
        return dict(
            stats=stats,
            effects=effects,
            recovered=stats["context"]["pair"] >= 0.60
            and stats["context"]["ci"][0] > 0.5,
        )

    totals = []
    for t in TASKS:
        blocks = []
        for a in MODELS:
            k = a + "-" + t
            y, g, pred = load(root, out, a, t, "test")
            gate = gates["table"][k]
            for main, chosen in (("context", "gated"), ("ordinary", "ordinary_gated")):
                pred[chosen] = (
                    pred[main] if gate[main]["accepted"] else pred["incumbent"]
                )
            names = sorted(pred)
            good = np.stack([pred[m] == y for m in names], 1).reshape(
                -1, 2, 2, len(names)
            )
            obs = np.stack([good.all(2).mean(1), good.mean((1, 2)), good.all((1, 2))])
            blocks.append(obs)
            table = {}
            for j, m in enumerate(names):
                c = _compare(y, pred["incumbent"], pred[m], g)
                table[m] = dict(
                    **c,
                    items=int(good[:, :, :, j].sum()),
                    worlds=int(good[:, :, :, j].all((1, 2)).sum()),
                    ties=int((pred[m] < 0).sum()),
                )
            choice = read(out / k / "choice.json")
            cells[k] = dict(
                metrics=table,
                gate=gate,
                recipe=choice["recipe"],
                incumbent=choice["incumbent"],
                n=len(g) // 2,
                bytes=choice["bytes"],
                text=choice["text"]["best"]["recipe"],
                ordinary=choice["recipes"]["ordinary"],
            )
        block = np.mean(blocks, 0)
        n = block.shape[1]
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        draws = weights @ block[0] / n
        totals.append(block.mean(1))
        boot.append(draws)
        tasks[t] = describe(totals[-1], draws)
    return dict(
        seal=gates["seal"],
        cells=cells,
        tasks=tasks,
        summary=describe(np.mean(totals, 0), np.mean(boot, 0)),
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
        write(a.gates, decisions(a.root, a.out))
