"""Score the sealed decisions only after all arms have predictions. No model required."""

import argparse, json
from pathlib import Path
import numpy as np
from catalog import SEEDS, MODES, VOCAB, read, digest, panel


def difference(a, b):
    delta = a.astype(float) - b.astype(float)
    avg = delta.mean(0)
    rng = np.random.default_rng(35)
    boots = np.concatenate(
        [avg[rng.integers(0, len(avg), (250, len(avg)))].mean(1) for _ in range(40)]
    )
    return dict(
        points=float(avg.mean() * 100),
        ci=(np.quantile(boots, [0.025, 0.975]) * 100).tolist(),
        seeds=(delta.mean(1) * 100).tolist(),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def margins(z, y):
    gold = np.take_along_axis(z, y[:, :, None], 2).squeeze(2)
    return gold - np.where(np.arange(z.shape[-1]) == y[:, :, None], -np.inf, z).max(2)


def verify_labels(inputs, task, y):
    if task == "paths":
        if len(y) != 1024 or [r["stage"] for r in inputs] != [6] * 512 + [7] * 512:
            raise ValueError("Missing path group")
        for i, r in enumerate(inputs):
            for j, s in enumerate(r["x"]):
                words = s.splitlines()[0].split()[1:]
                steps = [VOCAB.index(w) for w in words]
                x = sum(t % 3 - 1 for t in steps)
                v = sum(t // 3 - 1 for t in steps)
                if len(words) != r["stage"] or y[i, j] != 4 + np.sign(x) + 3 * np.sign(
                    v
                ):
                    raise ValueError("Incorrect direction")
    else:
        if len(y) != 872 or len(set(r["id"] for r in inputs)) != 872:
            raise ValueError("Missing reviews")
        for r in inputs:
            a, b = r["x"]
            if (
                "negative (B) positive" not in a
                or a.replace("negative (B) positive", "positive (B) negative") != b
            ):
                raise ValueError("Bad answer permutation")


def score(data, folder, lock, task):
    d = folder / "evaluation"
    ev = read(d / "eval.json")
    if (
        digest(d / "scores.npz") != ev["score"]
        or digest(data / "inputs.json") != ev["inputs"]
        or len(ev["old"]) != 96
        or len(lock) != len(SEEDS)
    ):
        raise ValueError("Missing evidence")
    rows = panel(data, "inputs")
    target = np.array(panel(data, "answers"))
    ids = np.asarray(ev["ids"])
    y = np.stack([target, len(ids) - 1 - target], 1)
    verify_labels(rows, task, y)
    names = list(lock[str(SEEDS[0])])
    keys = {"base": ["base"] * len(SEEDS)}
    for name in names:
        keys[name] = []
        for s in map(str, SEEDS):
            case = lock[s][name]
            expected = (
                f'{s}-{case["choice"]}-{case["block"]}' if case["block"] else "base"
            )
            if ev["assignments"][s][name] != expected:
                raise ValueError("Different decision")
            keys[name].append(expected)
    gold = ev["old"]

    def old(k):
        if len(ev["protected"][k]) != 96 or any(
            len(b) != len(a) or not a for a, b in zip(gold, ev["protected"][k])
        ):
            raise ValueError("Invalid protected continuations")
        return np.asarray([a == b for a, b in zip(gold, ev["protected"][k])])

    pre = old("base")
    pairs = {}
    result = {}
    with np.load(d / "scores.npz", allow_pickle=False) as f:
        values = {}
        for k in set(x for a in keys.values() for x in a):
            z = f[k].reshape(len(y), 2, len(ids))
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite predictions")
            values[k] = (
                margins(z, y) > 0,
                f[k + "#raw"].reshape(len(y), 2) == ids[y],
                old(k),
            )
    for name, items in keys.items():
        ok, raw, protected = map(np.stack, zip(*(values[k] for k in items)))
        both = pairs[name] = ok.all(2)
        lost = ~protected & pre
        gained = protected & ~pre
        by_skill = {}
        for i, skill in enumerate(("reasoning", "coding", "knowledge")):
            cut = slice(32 * i, 32 * i + 32)
            by_skill[skill] = dict(
                before=int(pre[cut].sum()),
                lost=lost[:, cut].sum(1).tolist(),
                gained=gained[:, cut].sum(1).tolist(),
            )
        out = dict(
            pair=float(both.mean() * 100),
            item=float(ok.mean() * 100),
            raw_pair=float(raw.all(2).mean() * 100),
            per_seed=both.sum(1).tolist(),
            blocked=int(lost.any(1).sum()),
            by_skill=by_skill,
            losses=lost.sum(1).tolist(),
            gains=gained.sum(1).tolist(),
            read_seconds=ev["prefill"]
            + float(np.mean([ev["clock"][k] for k in items])),
        )
        if task == "paths":
            out["by_length"] = [
                float(v.mean() * 100) for v in np.split(both, 2, axis=1)
            ]
        if name != "base":
            group = [lock[str(s)][name] for s in SEEDS]
            for field in ("decision_seconds", "fit_seconds", "cold_setup"):
                out[field] = float(np.mean([c[field] for c in group]))
            out["cold_total"] = sum(
                out[f]
                for f in (
                    "decision_seconds",
                    "fit_seconds",
                    "cold_setup",
                    "read_seconds",
                )
            )
            out["choices"] = [c["choice"] for c in group]
            out["blocks"] = [c["block"] for c in group]
            out["updates"] = [c["receipt"]["charged"] for c in group]
        result[name] = out
    paired = {
        k: difference(pairs["persistent"], pairs[k])
        for k in (
            "plain",
            "hard",
            "active",
            "accuracy",
            "joint",
            "shifted",
            "swap",
            "base",
        )
    }
    winner = result["persistent"]["choices"]
    continued = np.stack([pairs[k][i] for i, k in enumerate(winner)])
    available = np.stack([pairs["short_" + k] for k in MODES])
    selected = np.stack([available[MODES.index(k), i] for i, k in enumerate(winner)])
    np.testing.assert_array_equal(selected, pairs["persistent"])
    ceiling = available.mean(2).max(0)
    p = paired["plain"]
    success = bool(
        p["points"] >= 3
        and p["ci"][0] > 0
        and min(paired[k]["points"] for k in ("hard", "active")) >= 0
    )
    trial_seconds = sum(
        sum(
            read(folder / str(seed) / mode / f"{i}.json")["seconds"]
            for i in range(1, 13)
        )
        for seed in SEEDS
        for mode in MODES
    )
    setup = [read(folder / str(seed) / "setup.json") for seed in SEEDS]
    epochs = 4 if task == "paths" else 1
    return dict(
        n=len(y),
        strategies=result,
        effects=paired,
        criterion=success,
        ceiling=float(100 * ceiling.mean()),
        hits=int((ceiling == selected.mean(1)).sum()),
        regret_points=((ceiling - selected.mean(1)) * 100).tolist(),
        selection_tax=difference(selected, continued),
        distinct=len(values),
        evaluation_seconds=ev["elapsed"],
        evaluation_setup=ev["setup"],
        guard_seconds=ev["guard_seconds"],
        factorial_seconds=trial_seconds,
        suffix_positions=12
        * setup[0]["width"]
        * (epochs * 256 + 2 * (32 if task == "paths" else 64)),
        parameters=setup[0]["parameters"],
        profile=setup[0]["profile"],
        worst_prefix_error=max(x["error"] for x in setup),
    )


def report(root):
    if digest(root / "locked.json") != read(root / "lock-hash.json")["sha256"]:
        raise ValueError("Broken decision seal")
    lock = read(root / "locked.json")
    expected = {(m, t) for m in ("q3", "s3") for t in ("paths", "reviews")}
    if not all((root / m / t / "evaluation/eval.json").is_file() for m, t in expected):
        raise ValueError("Need all four sets of predictions before opening the labels")
    return {
        m + "-" + t: score(root / "panels" / t, root / m / t, lock[m][t], t)
        for m, t in sorted(expected)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(report(p.parse_args().root), indent=2, allow_nan=False))
