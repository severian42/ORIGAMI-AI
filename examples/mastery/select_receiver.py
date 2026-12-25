"""Freeze train/dev-only readouts and predicted edge labels before opening test keys."""

from pathlib import Path
from collections import Counter
import argparse, time
import numpy as np
from corpus import fetch, read, write, digest
from origami.evolve import MasteryGate


def split(data, key):
    i, y = np.asarray(fetch(data, key)).T
    return np.stack([i * 2, i * 2 + 1], 1), np.stack([y, 8 - y], 1)


def pooled(z):
    return z + z.reshape(-1, 2, 9)[:, ::-1, ::-1].reshape(-1, 9)


def classify(z):
    return np.where((z == z.max(1, keepdims=True)).sum(1) == 1, z.argmax(1), -1)


def counts(pred, panel):
    ix, y = panel
    h = pred[ix] == y
    return int(h.all(1).sum()), int(h.sum())


def gram(x, tr):
    h = x.astype(np.float64)
    h -= h[tr].mean(0)
    h /= np.maximum(1e-10, np.linalg.norm(h, axis=1, keepdims=True))
    return h @ h[tr].T


def ridge(g, tr, y):
    for reg in (0.003, 0.1, 1.0):
        yield reg, g @ np.linalg.solve(g[tr] + np.eye(len(tr)) * reg, np.eye(9)[y])


def lexical(text, train):
    def grams(s):
        s = " " + s.lower().strip() + " "
        return Counter(s[i : i + n] for n in range(2, 6) for i in range(len(s) - n + 1))

    features = [grams(s) for s in text]
    tr = train[0][:, 0] // 2
    vocab = sorted(set.union(*(set(features[i]) for i in tr)))
    x = np.array([[r[k] for k in vocab] for r in features])
    weights = np.log((1 + len(tr)) / (1 + (x[tr] > 0).sum(0))) + 1
    g = gram(np.log1p(x) * weights, tr)
    for reg, z in ridge(g, tr, train[1][:, 0]):
        yield str(reg), np.stack([z, z[:, ::-1]], 1).reshape(-1, 9)


def choose(data, arch, out):
    t = time.perf_counter()
    out.mkdir(exist_ok=False)
    cache = read(arch / "cache.json")
    report = read(arch / "read.json")
    if (
        report["cache"] != digest(arch / "cache.json")
        or cache["inputs"] != digest(data / "manifest.json")
        or report["score"] != digest(arch / "read.npz")
    ):
        raise ValueError("Changed inputs")
    train, dev = split(data, "train"), split(data, "dev")
    tr = train[0].flatten()
    y = train[1].flatten()
    text = fetch(data, "text")
    if len(set(tr) & set(dev[0].flatten())) or len(set(tr)) != 268 or len(dev[0]) != 32:
        raise ValueError("Invalid split")
    preds = {}
    locked = {}

    def menu(name, options):
        rank = None
        scores = {}
        for key, z in options:
            if z.shape != (len(text) * 2, 9) or not np.isfinite(z).all():
                raise ValueError("Invalid receiver matrix")
            p = classify(z)
            teach = counts(p, train)
            val = counts(p, dev)
            scores[key] = dict(teach=teach, dev=val)
            priority = (teach[0] >= len(train[0]) * 0.95, *val)
            if rank is None or priority > rank:
                pick = key
                rank = priority
                preds[name + "#selected"] = p
            if key in ("full", "pooled"):
                preds[name + "#" + key] = p
        locked[name] = dict(selected=pick, eligible=bool(rank[0]), choices=scores)

    menu("text", lexical(text, train))
    exact = np.full(len(text) * 2, -1, int)
    exact[tr] = y
    preds["lookup"] = exact
    with np.load(arch / "read.npz", allow_pickle=False) as r:
        for name in ["base"] + sorted(report["files"]):
            prefix = "base" if name == "base" else name + "/full"

            def candidates():
                z = r[prefix]
                yield "full", z
                yield "pooled", pooled(z)
                layers = sorted(k for k in r if k.startswith(prefix + "@"))
                if len(layers) != 4:
                    raise ValueError("Need four readouts")
                for k in layers:
                    for reg, a in ridge(gram(r[k], tr), tr, y):
                        key = k.split("@")[1] + "-" + str(reg)
                        yield key, a
                        yield key + "-pooled", pooled(a)

            menu(name, candidates())
            entry = locked[name]
            if name != "base":
                path = arch / name / "trial.json"
                if digest(path) != report["files"][name]:
                    raise ValueError("Changed trial")
                log = read(path)
                ix, state = MasteryGate().select(log["trace"])
                if (
                    ix + 1 != log["best"]
                    or len(log["trace"]) != 64
                    or log["train_rows"] != 17152
                    or log["inputs"] != cache["inputs"]
                    or log["updates"] != 1088
                    or name != f"{log['mode']}-{log['seed']}"
                ):
                    raise ValueError("Mismatched budget or checkpoint")
                entry.update(checkpoint=ix + 1, action=state["action"])
                for side in ("upstream", "last"):
                    preds[name + "#" + side] = classify(r[name + "/" + side])
            raw = np.array(report["top"][prefix])
            ids = np.array(cache["ids"])
            preds[name + "#raw"] = np.where(
                (raw[:, None] == ids).any(1), (raw[:, None] == ids).argmax(1), -1
            )
        if len(locked) != 8:
            raise ValueError("Incomplete set of arms")
    # Preserve the exact verified vocabulary whenever it is available.
    for name in locked:
        preds[name + "#hybrid"] = np.where(exact >= 0, exact, preds[name + "#selected"])
    with (out / "locked.npz").open("xb") as f:
        np.savez(f, **preds)
    write(
        out / "choices.json",
        dict(
            menu=locked,
            source=digest(arch / "read.json"),
            predictions=digest(out / "locked.npz"),
            seconds=time.perf_counter() - t,
        ),
    )
    print(
        {k: (u["selected"], u["eligible"], u.get("action")) for k, u in locked.items()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "arch", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    choose(a.data, a.arch, a.out)
