"""Independently replay selection and score the research files with NumPy only."""

import argparse, json
from pathlib import Path
import numpy as np
from prepare import load, digest, read, split, compose, V

BASE = "preserve"
METHODS = (
    "shuffle",
    "staged",
    "output",
    "category",
    "scrambled",
    "intrinsic",
    "logitpath",
    "path",
)
CROSS = ("early", "late", "path_early", "path_late")
SEEDS = (89, 97)
SIZES = dict(
    single=80, held=160, long=160, public1=100, public2=100, public3=100, old=96
)


def check(ok):
    if not ok:
        raise ValueError("Incomplete or inconsistent curriculum record")


def audit(data):
    seen = set()
    records = {}
    train, dev, test = map(set, split())
    used = set()
    for panel in ("train", "dev", *list(SIZES)[:-1]):
        cases = load(data, panel)
        check(len(cases) == {"train": 256, "dev": 96, **SIZES}[panel])
        records[panel] = cases
        for r in cases:
            check(r["text"] not in seen)
            seen.add(r["text"])
        if panel.startswith("public"):
            continue
        source = set()
        for i in range(0, len(cases), 2):
            a, b = cases[i : i + 2]
            check(
                a["answer"] != b["answer"]
                and a["pair"] == b["pair"]
                and a["ids"][:-1] == b["ids"][:-1]
                and a["entities"] == b["entities"]
                and a["order"] == b["order"]
                and a["path"][:-1] == b["path"][:-1]
            )
            for r in (a, b):
                source.update(r["ids"])
                path = r["path"]
                check(
                    r["stage"] == len(path) == len(r["ids"])
                    and compose(path) == r["answer"]
                )
                edges = {"".join(sorted(x)) for x in zip(path, path[1:])}
                check(edges <= {"train": train, "dev": dev}.get(panel, test))
        check(used.isdisjoint(source))
        used.update(source)
    return records


def validate(root, data, records):
    doc = read(root / "test.json")
    dev = read(root / "dev.json")
    lock = read(root / "lock.json")
    check(
        lock["hashes"]
        == [digest(root / p) for p in ("dev.json", "33/fit.json", "33sum/fit.json")]
    )
    check(
        doc["lock"] == digest(root / "lock.json")
        and doc["hidden"] == digest(root / "hidden.npz")
    )
    check(doc["fits"] == [digest(root / str(i) / "fit.json") for i in SEEDS])
    check(
        doc["digits"] == dev["digits"]
        and len(set(t[0] for t in doc["digits"].values())) == 9
    )
    for item, sizes in [(dev, dict(dev=96)), (doc, SIZES)]:
        check(item["panel"] == [p for p, n in sizes.items() for _ in range(n)])
        check(len(item["expected"]) == sum(sizes.values()))
        check(
            all(
                len(v) == len(item["panel"])
                and all(type(x) is int and x >= 0 for x in v)
                for v in item["top"].values()
            )
        )
        expected = [
            doc["digits"][x["answer"]][0]
            for p in sizes
            if p != "old"
            for x in records[p]
        ]
        check(expected == item["expected"][: len(expected)] and item["checks"] >= 2)
        check(
            item["inputs"] == digest(data / "manifest.json")
            and item["model"] == doc["model"]
        )
    ranks = {}
    for m in METHODS:
        for i in range(2):
            name = f"{m}-{i}"
            good = np.array(dev["top"][name]) == dev["expected"]
            ranks[name] = [int(good.reshape(-1, 2).all(1).sum()), int(good.sum())]
    check(ranks == lock["scores"])
    best = {m: max([m + "-0", m + "-1"], key=ranks.get) for m in METHODS}
    # Rank on both scores, then favor lower lr, then listed method order.
    check(
        best == lock["best"]
        and lock["rival"]
        == max(METHODS[:4], key=lambda m: (*ranks[best[m]], -int(best[m][-1])))
    )
    check(
        set(doc["top"]) == {BASE} | {f"{m}.{i}" for m in METHODS + CROSS for i in SEEDS}
    )
    costs = {}
    for name in ("33", "33sum", "89", "97"):
        folder = root / name
        d = read(folder / "fit.json")
        seed = int(name[:2])
        check(
            d["inputs"] == doc["inputs"]
            and d["model"] == doc["model"]
            and d["arch"] == doc["arch"]
        )
        keys = (
            set(best.values())
            if seed != 33
            else {
                f"{m}-{j}"
                for m in (METHODS[:6] if name == "33" else METHODS[6:])
                for j in range(2)
            }
        )
        check(set(d["log"]) == keys and d["checks"] >= len(keys) + 1)
        summary = {}
        for k in sorted(keys):
            p = folder / (k + ".json")
            t = read(p)
            check(
                digest(p) == d["log"][k]
                and digest(p.with_suffix(".npz")) == t["sha256"]
                and t["model"] == doc["model"]
            )
            m, j = k.split("-")
            cfg = t["config"]
            check(
                cfg["seed"] == seed
                and cfg["lr"] == [0.00012, 0.0004][int(j)]
                and (
                    cfg["steps"],
                    cfg["batch"],
                    cfg["depth"],
                    cfg["rank"],
                    cfg["geometry_weight"],
                )
                == (48, 16, 2, 8, 2.0)
            )
            check(
                cfg["curriculum"]
                == {
                    "scrambled": "intrinsic",
                    "path": "intrinsic",
                    "logitpath": "output",
                }.get(m, m)
            )
            check(
                t["stats"]["curriculum"]["distinct"] == 128
                and t["work"]["updates"] == 48
            )
            summary[k] = [
                round(t["seconds"], 4),
                t["work"]["fit_positions"],
                t["work"]["vocab_rows"],
            ]
        check(
            len({v[1] for k, v in summary.items() if not k.startswith("shuffle")}) == 1
        )
        costs[name] = dict(
            setup=d["setup"],
            seconds=d["seconds"],
            prefix=d["prefix_positions"],
            trials=summary,
        )
    return (
        doc,
        lock,
        dict(
            phase=costs,
            dev=dev["seconds"],
            test=doc["seconds"],
            checks=dev["checks"]
            + doc["checks"]
            + sum(read(root / i / "fit.json")["checks"] for i in costs),
        ),
    )


def probe(h, rows):
    """Single-step ridge to a fixed keypad. No compound example is used to fit it."""
    x = h.astype(np.float64)
    x /= np.sqrt((x * x).mean(1, keepdims=True) + 1e-8)
    x -= x[:80].mean(0)
    y = np.asarray([V[r["answer"]] for r in rows], float)
    g = x[:80] @ x[:80].T
    w = x[80:] @ x[:80].T @ np.linalg.inv(g + np.eye(80) * 0.1 * g.trace() / 80)

    from origami.evolve import predict_coordinates

    estimated = predict_coordinates(h[:80], y[:80], h[80:])
    np.testing.assert_allclose(
        estimated, w @ (y[:80] - y[:80].mean(0)) + y[:80].mean(0), rtol=1e-8, atol=1e-9
    )

    def predict(t):
        xy = w @ (t - t.mean(0)) + t.mean(0)
        code = np.array(list(V.values()))
        pred = code[((xy[:, None, :] - code) ** 2).sum(2).argmin(1)]
        return (pred == y[80:]).all(1)

    def gram(a):
        c = a - a.mean(0)
        k = c @ c.T
        return k / max(np.linalg.norm(k), 1e-12)

    delta = np.asarray([np.sum([V[s] for s in r["path"]], 0) for r in rows[80:]])
    return dict(
        paired_direction=int(
            (
                ((estimated[::2] - estimated[1::2]) * (delta[::2] - delta[1::2])).sum(1)
                > 0
            ).sum()
        ),
        cka=round(float((gram(x[80:]) * gram(y[80:])).sum()), 9),
        sum_cka=round(float((gram(x[80:]) * gram(delta)).sum()), 9),
        read=int(predict(y[:80]).sum()),
        permuted=int(predict(np.random.default_rng(26).permutation(y[:80])).sum()),
        pairs=int(predict(y[:80]).reshape(-1, 2).all(1).sum()),
    )


def report(root, data):
    records = audit(data)
    d, lock, cost = validate(root, data, records)
    names = [BASE] + [f"{m}.{s}" for m in METHODS + CROSS for s in SEEDS]
    good = {k: np.array(d["top"][k]) == d["expected"] for k in names}
    pairs = {k: v[80:400].reshape(-1, 2).all(1) for k, v in good.items()}
    case = records["single"] + records["held"] + records["long"]
    by_item = {}
    with np.load(root / "hidden.npz", allow_pickle=False) as z:
        check(set(z.files) == {BASE} | {f"{m}.{s}" for m in METHODS for s in SEEDS})
        for k in names:
            g = good[k]
            q = pairs[k]
            counts = {p: int(g[np.asarray(d["panel"]) == p].sum()) for p in SIZES}
            invalid = int(
                (
                    ~np.isin(d["top"][k][:700], [v[0] for v in d["digits"].values()])
                ).sum()
            )
            v = dict(
                counts=counts,
                invalid=invalid,
                both=[int(q[:80].sum()), int(q[80:].sum())],
                old_lost=int((good[BASE] & ~g)[700:].sum()),
                lost=int((pairs[BASE] & ~q).sum()),
                new=int((q & ~pairs[BASE]).sum()),
            )
            if k in z:
                h = z[k]
                check(h.ndim == 2 and h.shape[0] == 400 and np.isfinite(h).all())
                v["probe"] = probe(h, case)
                if k != BASE:
                    # Exploratory. Isolate the part written by the first active block.
                    change = h - z[BASE]
                    v["relative_rms"] = round(
                        float(
                            np.linalg.norm(change.astype(float))
                            / np.linalg.norm(z[BASE].astype(float))
                        ),
                        9,
                    )
                    if np.any(change[:80] != change[0]):
                        v["update_probe"] = probe(change, case)
            by_item[k] = v

    def mean(m):
        return np.mean([pairs[BASE if m == BASE else f"{m}.{s}"] for s in SEEDS], 0)

    rng = np.random.default_rng(332)
    draw = rng.integers(0, 80, (10000, 2, 80)) + np.array([0, 80])[None, :, None]
    groups = np.array([r["path"][0] for r in case[80::2]])
    resample = rng.integers(0, 8, (10000, 8))

    def compare(m, c):
        dif = mean(m) - mean(c)
        groups_mean = np.array([dif[groups == x].mean() for x in sorted(set(groups))])

        def ci(a):
            return np.percentile(100 * a, [2.5, 97.5]).tolist()

        return [
            float(dif.mean() * 100),
            ci(dif[draw].mean((1, 2))),
            ci(groups_mean[resample].mean(1)),
        ]

    contrasts = {
        m: {c: compare(m, c) for c in (BASE,) + METHODS if c != m}
        for m in ("intrinsic", "path")
    }
    return dict(
        model=d["model"],
        arch=d["arch"],
        lock=lock,
        cost=cost,
        scores=by_item,
        pp=contrasts,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.root, a.data), sort_keys=True, indent=2, allow_nan=False))
