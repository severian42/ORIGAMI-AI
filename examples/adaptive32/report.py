"""Recount matched selection, counterfactual predictions and held-out residual transfer on CPU."""

import argparse, json
from pathlib import Path
import numpy as np
from decide import decide, read, menus, evidence, BASE
from fit import load, sha, METHODS, RATES, STEPS, SEED
from prepare import SOURCES, grams


def check(condition):
    if not condition:
        raise ValueError("Inconsistent 3.2 study records")


def tasks(panel):
    return np.array([k.split("-")[0] for k in panel["keys"]])


def paired(delta, task):
    rng = np.random.default_rng(3201)
    means = []
    for t in SOURCES:
        part = delta[task == t]
        means.append(part[rng.integers(0, len(part), size=(10000, len(part)))].mean(1))
    return dict(
        delta=float(delta.mean()),
        interval=np.quantile(np.mean(means, axis=0), [0.025, 0.975]).tolist(),
    )


def probe(d, z, h, u):
    """A direction fitted on one development format, kept fixed on all novel layouts."""
    y = np.asarray(d["gold"])
    target = np.asarray(z["gold"])

    def antisymmetric(x, panel):
        pair = x.reshape(len(panel["keys"]), len(panel["views"]), 2, -1)
        return (pair[:, :, 0] - pair[:, :, 1]).astype(np.float64)

    train = antisymmetric(h, d)[:, 0]
    held = antisymmetric(u, z)

    def estimate(shuffle):
        values = []
        for t in SOURCES:
            a = tasks(d) == t
            b = tasks(z) == t
            gold = y[a].copy()
            if shuffle:
                np.random.default_rng(3207).shuffle(gold)
            left, right = [train[a][gold == k].mean(0) for k in (0, 1)]
            projection = ((held[b] - (left + right) * 0.5) * (right - left)).sum(-1)
            by_class = [
                (projection[target[b] == k] * (2 * k - 1) > 0).mean() for k in (0, 1)
            ]
            values.append(float(np.mean(by_class)))
        return dict(macro=float(np.mean(values)), by_task=dict(zip(SOURCES, values)))

    # Exploratory distribution for the negative control. Balanced training makes
    # the midpoint independent of each within-task label permutation.
    rng = np.random.default_rng(3229)
    null = []
    for t in SOURCES:
        a = tasks(d) == t
        b = tasks(z) == t
        train_t = train[a]
        scores = (held[b] - train_t.mean(0)) @ train_t.T
        y0 = y[a] * 2 - 1
        perm = np.stack([rng.permutation(y0) for _ in range(500)])
        null_proj = scores @ perm.T
        null.append(
            np.mean(
                [
                    (null_proj[target[b] == k] * (2 * k - 1) > 0).mean((0, 1))
                    for k in (0, 1)
                ],
                0,
            )
        )
    dist = np.mean(null, 0)
    real = estimate(False)
    return dict(
        transfer=real,
        shuffled=estimate(True),
        permuted_band=np.quantile(dist, [0.025, 0.975]).tolist(),
        permutation_p=float((1 + (dist >= real["macro"]).sum()) / 501),
    )


def recount(root, data):
    meta = read(root / "fit.json")
    lock = read(root / "selection.json")
    check(meta["inputs"] == sha(data / "hashes.json") and lock == decide(root))
    d = read(root / "dev.json")
    z = read(root / "eval.json")
    check(
        z["selection"] == sha(root / "selection.json")
        and z["views"] == ["dialog", "record", "form"]
    )
    check(
        set(z["names"]) == {*d["names"], "early", "late"}
        and len(z["names"]) == 19
        and len(d["names"]) == 17
    )
    check(z["labels"] == d["labels"] and len(set(z["labels"])) == 2)
    check(len(d["guard_gold"]) == 36 and len(z["guard_gold"]) == 96)
    seen = set()
    for part, doc, n in (("eval", z, 100), ("train", None, 16), ("dev", d, 32)):
        rows = load(data, part)
        for r in rows:
            ids = grams(r)
            check(not ids & seen)
            seen.update(ids)
        if doc is not None:
            check(
                [r.key for r in rows] == doc["keys"]
                and [r.correct for r in rows] == doc["gold"]
            )
            check(sha(root / (part + "-hidden.npz")) == doc["hidden"])
            check(
                doc["checks"] >= 4 and all(sum(tasks(doc) == k) == n for k in SOURCES)
            )
        else:
            check(len(rows) == 48)
    work = None
    trials = {}
    for m in METHODS:
        for ix, lr in enumerate(RATES):
            k = m + "-" + str(ix)
            path = root / (k + ".json")
            info = read(path)
            check(
                sha(path) == meta["log"][k]
                and info["sha256"] == sha(root / (k + ".npz"))
            )
            cfg = info["config"]
            check(
                info["model"] == meta["model"]
                and cfg["seed"] == SEED
                and cfg["format_objective"] == m
                and cfg["lr"] == lr
            )
            check(
                info["stats"]["formats"]["distinct"] == 192
                and info["work"]["updates"] == STEPS
                and cfg["batch"] == 16
            )
            if work is None:
                work = info["work"]
            check(info["work"] == work)
            trials[k] = info["wall"]
    check(meta["checks"] >= 18)
    task = tasks(z)
    raw = evidence(z)
    names = z["names"]
    fam = np.asarray(z["familiar"]) == np.take(z["labels"], z["gold"])

    def vectors(keys):
        ok = np.stack([raw[k].hits for k in keys])
        strict = ok.all((2, 3))
        first = fam[[names.index(k) for k in keys]]
        old = np.stack([raw[k].protected for k in keys])
        return dict(
            joint=strict.mean(0),
            ordinary=ok.mean((0, 2, 3)),
            familiar=first.mean(0),
            lost=(raw[BASE].protected & ~old).sum(1),
            gained=(~raw[BASE].protected & old).sum(1),
        )

    base = vectors([BASE])

    def summary(keys):
        v = vectors(keys)
        success = v["joint"]
        net = success - base["joint"]
        return dict(
            keys=keys,
            joint=float(success.mean()),
            ordinary=float(v["ordinary"].mean()),
            familiar=float(v["familiar"].mean()),
            by_task={t: float(success[task == t].mean()) for t in SOURCES},
            fixed=float(net[base["joint"] == 0].sum()),
            broken=float(-net[base["joint"] == 1].sum()),
            lost=v["lost"].tolist(),
            gained=v["gained"].tolist(),
        )

    policies = {}
    for rule, p in lock["choices"].items():
        policies[rule] = {m: summary([p[m]]) for m in (*METHODS, "all")}
        policies[rule]["matched"] = summary([p[f"rotate{i}"] for i in range(4)])
    chosen = policies["adaptive"]
    main = vectors(chosen["matched"]["keys"])["joint"]
    rivals = {
        k: paired(main - vectors(chosen[k]["keys"])["joint"], task) for k in METHODS
    }
    rivals[BASE] = paired(main - base["joint"], task)
    top = max(METHODS, key=lambda k: chosen[k]["joint"])
    passed = all(
        rivals[k]["delta"] >= 0.02 and rivals[k]["interval"][0] > 0 for k in METHODS
    )
    passed = (
        passed
        and rivals[BASE]["delta"] > 0
        and max(chosen["matched"]["lost"]) == 0
        and chosen["matched"]["familiar"] >= chosen[top]["familiar"] - 0.01
    )
    both = lock["ablate"]
    with (
        np.load(root / "dev-hidden.npz", allow_pickle=False) as a,
        np.load(root / "eval-hidden.npz", allow_pickle=False) as b,
    ):
        measurements = {k: probe(d, z, a[k], b[k]) for k in (BASE, both)}
        before, after = b[BASE], b[both]
        rms = float(np.sqrt(np.mean((after - before) ** 2) / np.mean(before**2)))
    check(np.isfinite(rms))
    ablation = {k: summary([k]) for k in (BASE, both, "early", "late")}
    ablation["interaction"] = (
        ablation[both]["joint"]
        - ablation["early"]["joint"]
        - ablation["late"]["joint"]
        + ablation[BASE]["joint"]
    )
    # Secondary failure analysis. Does the better A/B token even win?
    readout = {}
    for k in (BASE, both, "early", "late"):
        v = raw[k]
        invalid = ~np.isin(np.asarray(z["top"])[names.index(k)], z["labels"])
        readout[k] = dict(
            invalid_by_layout=invalid.sum((0, 2)).tolist(),
            accuracy_by_layout=v.hits.mean((0, 2)).tolist(),
            forced=float((v.margins > 0).mean()),
            recovered=int(((v.margins > 0) & invalid).sum()),
            ties=int((v.margins == 0).sum()),
            evidence=float((v.margins.mean(2) > 0).mean()),
            both_orders=float(v.hits.all(2).mean()),
        )
    oracle = max(menus()["all"] + [BASE], key=lambda k: raw[k].hits.all((1, 2)).sum())
    return dict(
        architecture=meta["arch"],
        readout=readout,
        passed=bool(passed),
        policies=policies,
        matched_comparisons=rivals,
        oracle=summary([oracle]),
        ablation=ablation,
        geometry=dict(relative_rms=rms, probe=measurements),
        protected_initial=int(raw[BASE].protected.sum()),
        development=lock["choices"],
        costs=dict(
            per_fit=work,
            fit_seconds=meta["seconds"],
            setup_seconds=meta["setup"],
            dev_seconds=d["seconds"],
            test_seconds=z["seconds"],
            prefix_positions=[meta["prefix_positions"], d["prefix"], z["prefix"]],
            checks=meta["checks"] + d["checks"] + z["checks"],
            trial_seconds={
                m: sum(trials[k] for k in group) for m, group in menus().items()
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(json.dumps(recount(a.root, a.data), indent=2, allow_nan=False))
