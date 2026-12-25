"""Independent audit of cohort definitions, grades, selected actions and costs."""

from lock36 import RULES, TASKS, ARCH, SEEDS, selections, load
from panel36 import read, digest, panel, SOURCE, PINS, VOCAB
from pathlib import Path
import argparse, numpy as np


def sources(cases, task, raw):
    rows = panel(cases, "inputs")
    y = panel(cases, "answers")
    expected = {"paths": 512, "sst2": 872, "mrpc": 408, "rte": 277}
    if len(rows) != expected[task] or len(rows) != len(y):
        raise ValueError("Missing data")
    if task == "paths":
        for r, k in zip(rows, y):
            for j, v in enumerate(r["x"]):
                indices = [VOCAB.index(w) for w in v.splitlines()[0].split()[1:]]
                x = sum(i % 3 - 1 for i in indices)
                h = sum(i // 3 - 1 for i in indices)
                if len(indices) not in (8, 9) or 4 + np.sign(x) + 3 * np.sign(h) != (
                    8 - k if j else k
                ):
                    raise ValueError("Wrong route")
                if [
                    VOCAB.index(t) for t in r["alt"][j].split(".")[0].split()[1::2]
                ] != indices:
                    raise ValueError("Wrong alternate")
    elif raw:
        import pyarrow.parquet as pq

        path = raw / f"{task}-validation.parquet"
        if digest(path) != PINS["data/" + path.name]:
            raise ValueError("Changed raw panel")
        sources = pq.read_table(path).to_pylist()
        if len(sources) != len(rows):
            raise ValueError("Missing cases")
        for s, r, k in zip(sources, rows, y):
            if s["label"] != k or r["id"] != "val" + str(s["idx"]):
                raise ValueError("Bad reference")
            for p in r["x"] + r["alt"]:
                if any(" ".join(s[name].split()) not in p for name in SOURCE[task]):
                    raise ValueError("Bad source")
            words = dict(
                sst2=("negative", "positive"), mrpc=("no", "yes"), rte=("yes", "no")
            )[task]
            for j, (a, b) in enumerate((words, words[::-1])):
                if not r["x"][j].endswith(f"(A) {a} (B) {b}\nChoice:") or not r["alt"][
                    j
                ].endswith(f"A: {a} B: {b}\nAnswer:"):
                    raise ValueError("Option mismatch")
    return np.asarray(y)


def grade(z, receipt, y):
    r = receipt["choice"]
    inv = np.array(receipt["inverse"])
    method = r["method"]
    w = receipt["weights"]
    a = z[:, 0].astype(float)
    b = z[:, 1].astype(float)

    def soft(x):
        h = np.exp(x - x.max(1)[:, None])
        return h / h.sum(1)[:, None]

    if method == "center":
        a -= w["bias"][0]
        b -= w["bias"][1]
    elif method != "raw":
        b = b[:, inv]
        if method == "forward":
            v = a
        elif method == "backward":
            v = b
        elif method == "pool":
            v = a + b
        else:
            a = a - a.mean(1)[:, None]
            b = b - b.mean(1)[:, None]
            v = 0.0
            if method == "product":
                x = np.column_stack((soft(a), soft(b), soft(a) * soft(b)))
            elif method == "ridge":
                x = np.column_stack((a, b))
            elif method == "residual":
                v = soft((a + b) * 0.5)
                d = 0.5 * soft(a) - 0.5 * soft(b)
                x = np.column_stack((d, d * v, d**2))
            else:
                raise ValueError("Unknown action")
            v = v + np.clip((x - w["mu"]) / w["sd"], -6, 6).dot(w["weight"]) + w["bias"]
        a = v
        b = v[:, inv]

    def hit(x, k):
        return x[np.arange(len(k)), k] > np.sort(x, axis=1)[:, -2]

    good = np.column_stack((hit(a, y), hit(b, inv[y])))
    return float(good.mean()), int(good.all(1).sum())


def check(root, raw):
    locks = load(root)
    results = read(root / "results.json")
    total = steps = 0
    for task in TASKS:
        y = sources(root / "cases" / task, task, raw)
        for arch in ARCH:
            d = root / arch / task
            ev = read(d / "evaluation" / "eval.json")
            table = results["cells"][arch + "-" + task]["methods"]
            with np.load(d / "evaluation" / "scores.npz", allow_pickle=False) as f:
                scores = dict(f)
            for i, seed in enumerate(map(str, SEEDS)):
                j = locks[arch][task][seed]
                for row in j["cost"][1:]:
                    if row["sha"] != digest(d / seed / (str(row["epoch"]) + ".npz")):
                        raise ValueError("Snapshot mismatch")
                steps += j["cost"][-1]["epoch"] * 8
                for key in RULES:
                    plan = selections(j)[key]
                    c = plan["choice"]
                    model = "base" if not c["updates"] else f'{seed}-{c["updates"]//8}'
                    pred = scores[f'{model}.{c["form"]}']
                    item, both = grade(pred, plan, y)
                    v = table[key]
                    losses = sum(
                        x == z and w != z
                        for x, w, z in zip(
                            ev["protected"]["base"], ev["protected"][model], ev["gold"]
                        )
                    )
                    if (
                        item != v["seeds"][i]
                        or both != v["both_count"][i]
                        or losses != v["traces"]["lost"][i]
                    ):
                        raise ValueError(
                            ("Different held-out count", arch, task, seed, key)
                        )
                    total += 1
    if total != 24 * len(RULES) or steps != 2688:
        raise ValueError("Missing trial")
    print("Recounted", total, "receiver decisions and", steps, "training updates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--raw", type=Path)
    a = p.parse_args()
    check(a.root, a.raw)
