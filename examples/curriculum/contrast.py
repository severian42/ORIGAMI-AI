"""Post-hoc: separate a response to the changed fact from a bias for one digit."""

import argparse, json
from pathlib import Path
import numpy as np
from origami.evolve import order_readout
from prepare import V, load, read, digest
from report import check, BASE, METHODS, SEEDS


def assign(z, y):
    # Both known endpoint labels are needed. This is a probe, never a deployable decoder.
    z = np.asarray(z, float).reshape(-1, 2, 9)
    keys = np.asarray(y).reshape(-1, 2)
    check(keys.shape[:1] == z.shape[:1] and (keys[:, 0] != keys[:, 1]).all())
    a = np.take_along_axis(z, keys[:, None, :], axis=2)
    signal, _ = order_readout(a[:, :, 0] - a[:, :, 1])
    return np.where(signal > 0, 1.0, np.where(signal == 0, 0.5, 0.0))


def scores(root, data):
    meta = read(root / "digits.json")
    d = read(root / "test.json")
    check(
        meta["data"] == digest(root / "digits.npz")
        and meta["test"] == digest(root / "test.json")
    )
    check(d["inputs"] == digest(data / "manifest.json") and meta["checks"] == 3)
    target = []
    pan = []
    for name in (
        "dev",
        "train",
        "single",
        "held",
        "long",
        "public1",
        "public2",
        "public3",
    ):
        cases = load(data, name)
        target.extend(int(r["answer"]) - 1 for r in cases)
        pan.extend([name] * len(cases))
    check(pan == meta["panel"])
    y = np.array(target)
    keys = np.array([d["digits"][k][0] for k in V])
    check(np.array_equal(keys[y[352:]], d["expected"][:700]))
    old = meta["old"]
    check(
        len(old["expected"]) == 96
        and [t[0] for t in old["expected"]] == d["expected"][700:]
    )

    def complete(k):
        return np.array(
            [x == y for x, y in zip(old["pred"][k], old["expected"], strict=True)]
        )

    rec = {}
    assignments = {}
    sl = slice(432, 752)
    with np.load(root / "digits.npz", allow_pickle=False) as raw:
        check(set(raw.files) == {BASE} | {f"{m}.{i}" for m in METHODS for i in SEEDS})
        for k in raw.files:
            z = raw[k].astype(float)
            top = np.asarray(meta["top"][k])
            check(z.shape == (1052, 9) and np.isfinite(z).all())
            check(top.shape == y.shape)
            delta = assign(z[sl], y[sl])
            assignments[k] = delta
            raw_pred = z.argmax(1)
            centred = (z - z[:96].mean(0)).argmax(1)

            def panel(pred):
                hit = pred == y
                return dict(
                    train=int(hit[96:352].sum()),
                    single=int(hit[352:432].sum()),
                    compound=int(hit[sl].sum()),
                    both=int(hit[sl].reshape(-1, 2).all(1).sum()),
                    public=int(hit[752:].sum()),
                )

            rec[k] = dict(
                retention=complete(k).reshape(3, 32).sum(1).tolist(),
                lost=int((complete(BASE) & ~complete(k)).sum()),
                gained=int((complete(k) & ~complete(BASE)).sum()),
                assignment=float(delta.sum()),
                ties=int((delta == 0.5).sum()),
                changed=int((top[432:752:2] != top[433:752:2]).sum()),
                restricted=panel(raw_pred),
                centered=panel(centred),
                disagreements=int((top[352:] != d["top"][k][:700]).sum()),
                train=int((top[96:352] == keys[y[96:352]]).sum()),
                direct_only=int(np.isin(top, keys).sum()),
            )

    def avg(m):
        return (
            assignments[BASE]
            if m == BASE
            else np.mean([assignments[f"{m}.{s}"] for s in SEEDS], 0)
        )

    draw = (
        np.random.default_rng(334).integers(0, 80, (10000, 2, 80))
        + np.array([0, 80])[None, :, None]
    )

    def paired(a, b):
        diff = avg(a) - avg(b)
        return [
            float(diff.mean() * 100),
            *np.percentile(diff[draw].mean((1, 2)) * 100, [2.5, 97.5]).tolist(),
        ]

    return dict(
        results=rec,
        seconds=meta["seconds"],
        positions=meta["positions"],
        differences={
            m: {b: paired(m, b) for b in (BASE,) + METHODS if m != b}
            for m in ("intrinsic", "path")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(json.dumps(scores(a.root, a.data), indent=2, sort_keys=True, allow_nan=False))
