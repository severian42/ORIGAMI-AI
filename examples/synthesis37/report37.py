"""Two-stage scoring. Save the verification and protection decisions before challenge scoring."""

from lock37 import check, ARCH, TASKS, NAMES, sha, read, write
from origami.evolve.synthesis import _paired, _gate
from pathlib import Path
import argparse, numpy as np


def panel(root, out, a, t, s):
    f = root / "cases" / t / (s + ".truth")
    if sha(f) != read(root / "cases/data.json")[t + "/" + f.name]:
        raise ValueError("Labels changed")
    rows = read(f)
    with np.load(out / (a + "-" + t) / (s + ".npz"), allow_pickle=False) as arr:
        ids = arr["keys"].tolist()
        pred = {m: arr[m] for m in arr.files if m not in ("keys", "legacy")}
        old = arr["legacy"]
    if ids != [r[0] for r in rows]:
        raise ValueError("Misaligned prediction rows")
    y = np.array([r[1] for r in rows])
    c = len(read(root / "cases" / t / "labels.json"))
    truth = np.stack((y, c - 1 - y), 1)
    return pred, old, truth, [r[2] for r in rows]


def decisions(root, out):
    seal = check(root, out)
    table = {}
    for a in ARCH:
        for t in TASKS:
            k = a + "-" + t
            report = read(out / k / "selection.json")

            def count(s):
                pred, _, truth, _ = panel(root, out, a, t, s)
                return _paired(pred["existing"], pred["proposal"], truth)

            table[k] = _gate(report, count("verify"), count("protect"))
    return dict(seal=seal, cells=table)


def groups(keys):
    parent = list(range(len(keys)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(keys):
        for item in row:
            if item in seen:
                parent[find(i)] = find(seen[item])
            seen[item] = i
    return np.unique([find(i) for i in range(len(keys))], return_inverse=True)[
        1
    ].reshape(-1)


def audit(root, out, gates):
    if gates != decisions(root, out):
        raise ValueError("Verify first")
    with np.load(out / "q3-paths" / "test.npz", allow_pickle=False) as arr:
        methods = tuple(m for m in arr.files if m not in ("keys", "legacy")) + (
            "gated",
            "raw",
        )
    table = {}
    rng = np.random.default_rng(3701)
    draws = 10000
    combined = np.zeros((draws, len(methods)))
    for t in TASKS:
        pieces = []
        clusters = None
        for a in ARCH:
            k = a + "-" + t
            pred, old, y, g = panel(root, out, a, t, "test")
            gate = gates["cells"][k]
            report = read(out / k / "selection.json")
            pred["gated"] = pred["proposal"] if gate["accepted"] else pred["existing"]
            pred["raw"] = old[report["legacy_order"].index("raw")]
            all_wrong = ~(old == y).any(0)
            c = groups(g)
            if clusters is not None and not np.array_equal(c, clusters):
                raise ValueError("Different models saw different sources")
            clusters = c
            yes = np.stack([pred[m] == y for m in methods], axis=-1)
            pieces.append(yes.mean(1))
            per = {
                m: dict(
                    **_paired(pred["existing"], pred[m], y),
                    pair=int((pred[m] == y).all(1).sum()),
                    novel=int((all_wrong & (pred[m] == y)).sum()),
                )
                for m in methods
            }
            table[k] = dict(
                n=len(y),
                groups=int(c.max() + 1),
                all_wrong=int(all_wrong.sum()),
                methods=per,
                original_menu={
                    m: int((old[j] == y).sum())
                    for j, m in enumerate(report["legacy_order"])
                },
                gate=gate,
                recipe=report["recipe"],
                incumbent=report["incumbent"],
                bytes=report["bytes"],
                existing_dev=report["existing"][report["incumbent"]]["accuracy"],
                proposal_dev=report["searches"][report["selected"]]["best"]["accuracy"],
            )
        per_source = np.mean(pieces, axis=0)
        n = len(np.unique(clusters))
        mass = np.bincount(clusters)
        scores = np.stack(
            [np.bincount(clusters, weights=v) for v in per_source.T], axis=1
        )
        for j in range(0, draws, 250):
            w = rng.multinomial(n, np.full(n, 1 / n), size=250)
            combined[j : j + 250] += (w @ scores) / (w @ mass)[:, None] / len(TASKS)
    summary = {}
    for m in methods:
        rows = [v["methods"][m] for v in table.values()]
        summary[m] = dict(
            accuracy=float(np.mean([r["after"] / r["items"] for r in rows])),
            complete=float(np.mean([2 * r["pair"] / r["items"] for r in rows])),
            **{
                k: sum(r[k] for r in rows)
                for k in ("after", "broken", "rescued", "novel", "items")
            },
        )

    def effect(a, b):
        ci = np.quantile(
            combined[:, methods.index(a)] - combined[:, methods.index(b)],
            [0.025, 0.975],
        )
        delta = summary[a]["accuracy"] - summary[b]["accuracy"]
        return dict(
            gain=delta, interval=ci.tolist(), cleared=bool(delta >= 0.02 and ci[0] > 0)
        )

    effects = {
        x + "-" + y: effect(x, y)
        for x in ("proposal", "gated", "aligned")
        for y in methods
        if x != y
    }
    return dict(cells=table, summary=summary, effects=effects, seal=gates["seal"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "gates"):
        p.add_argument(k, type=Path)
    p.add_argument("--audit", type=Path)
    a = p.parse_args()
    if a.audit:
        write(a.audit, audit(a.root, a.out, read(a.gates)))
    else:
        write(a.gates, decisions(a.root, a.out))
