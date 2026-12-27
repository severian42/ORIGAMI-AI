"""Recompute activation gates from development and confirmation, then unlock scoring."""

from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import sys, json
import numpy as np
from study import (
    read,
    order,
    gold,
    indices,
    _choice,
    _choose,
    _confirm,
    _screen,
    _diagnose,
    _minimal,
)

TAGS = ("00", "01", "10", "11")
ARMS = {
    "bounded": ("repair", "inverse", "support"),
    "standard": ("rival", "ridge", "ridge_support"),
}


def unpack(data, tag, n):
    names = data["names"]
    layout = order(tag)
    assert len(names) == len(set(names)) == 4 and np.array_equal(layout, data["order"])
    out = []
    for row, batches in zip(layout, data["batches"], strict=True):
        tokens = []
        for rec in batches:
            for token, tie in zip(rec["answers"], rec["tied"], strict=True):
                tokens.append(
                    row[names.index(token)] if token in names and not tie else -1
                )
        assert len(tokens) == n
        out.append(tokens)
    return np.asarray(out)


def readsplit(path, root, tag, part):
    y = gold(root, tag, part)
    with np.load(path / (part + ".npz")) as data:
        s = {
            key: data[key]
            for key in data.files
            if key.startswith("pred_") or key in ("support", "scores", "ridge_support")
        }
    native = read(path / "native" / (part + ".json"))
    v = {k: unpack(native[k], tag, len(y)) for k in ("base", "repair", "rival")}
    return s, v, np.tile(y, (2, 1)), {k: t["seconds"] for k, t in native.items()}


def decision(split, arm):
    s, v, y, _ = split
    route, mode, confidence = ARMS[arm]
    p = _choice(s["pred_" + mode])
    return (
        v["base"],
        v[route],
        np.where((p >= 0) & (v[route] == p), s[confidence], -1.0),
        y,
    )


def count(b, p, y, group):
    # Denominators include all alias renderings, invalid tokens and abstentions.
    solved = p == y
    won = solved & (b != y)
    lost = (~solved) & (b == y)
    changes = solved.astype(float) - (b == y)
    delta = np.array([changes[:, group == i].mean() for i in range(12)])
    sims = delta[np.random.default_rng(72123).integers(0, 12, size=(10000, 12))].mean(1)
    return dict(
        n=y.size,
        correct=int(solved.sum()),
        fix=int(won.sum()),
        loss=int(lost.sum()),
        invalid=int((p < 0).sum()),
        wrong_change=int(((p != b) & ~solved).sum()),
        both=int(solved.all(0).sum()),
        gain=float(delta.mean()),
        ci=np.quantile(sims, [0.025, 0.975]).tolist(),
    )


def score(root, folder, archive, model):
    path = folder / model
    report = {"gates": {}, "natural": {}, "cost": {}, "panels": {}}
    for tag in TAGS:
        d = path / tag
        dev, confirm = [readsplit(d, root, tag, part) for part in ["dev", "confirm"]]
        gates = {}
        for arm in ARMS:
            candidate = _choose(*decision(dev, arm), 3)
            gates[arm] = _confirm(candidate, *decision(confirm, arm), 3)
        report["gates"][tag] = {k: asdict(v) for k, v in gates.items()}
    nat = defaultdict(Counter)
    for tag in ("00", "10"):
        for key, rows in read(path / tag / "natural.json").items():
            y = np.array(rows["gold"])
            c = nat[key[1:]]
            c["n"] += len(y)
            for mode, p in rows["pred"].items():
                c[mode] += int((np.array(p) == y).sum())
    report["natural"] = dict(nat)
    from origami.evolve.ground72 import _Gate

    for part in ["dev", "confirm", "fresh", "learned", "old"]:
        predictions = defaultdict(list)
        direct = Counter()
        cost = Counter()
        diagnoses = Counter()
        for tag in TAGS:
            d = path / tag
            split = readsplit(d, root, tag, part)
            s, v, y, times = split
            cost.update(times)
            for key in s:
                if key.startswith("pred_"):
                    direct[key[5:]] += int((_choice(s[key]) == y[0]).sum())
            direct["n"] += y.shape[1]
            for arm in ARMS:
                gate = _Gate(**report["gates"][tag][arm])
                b, a, h, _ = decision(split, arm)
                v[arm] = _screen(gate, b, a, h)
            if part == "old" and archive:
                old = read(archive / model / "native" / (tag + ".json"))["operator"]
                v["historic"] = unpack(old, tag, y.shape[1])
            for k, val in dict(v, truth=y).items():
                predictions[k].append(val)
            i, j, t = indices(tag[0], part)
            predictions["group"].append(i // (4 * (max(t) + 1)) + 6 * int(tag[0]))
            if part == "fresh":
                for rr, ii in zip(*np.where(v["base"] != y)):
                    scores = s["scores"][ii]
                    dg = _diagnose(scores, v["base"][rr, ii], v["repair"][rr, ii])
                    diagnoses[dg["status"]] += 1
                    oracle = _minimal(_choice(scores), y[rr, ii])
                    diagnoses["any_valid_path"] += int(bool(oracle))
                    diagnoses["errors"] += 1
                    if v["repair"][rr, ii] == y[rr, ii]:
                        diagnoses["correct_proposal"] += 1
                        diagnoses["correct_" + dg["status"]] += 1
        z = {k: np.concatenate(vals, axis=-1) for k, vals in predictions.items()}
        group = z.pop("group")
        truth = z.pop("truth")
        stats = {k: count(z["base"], a, truth, group) for k, a in z.items()}
        for x, r in [("bounded", "standard"), ("repair", "rival")]:
            stats[x + "_vs_" + r] = count(z[r], z[x], truth, group)
        if "historic" in z:
            stats["vs_historic"] = count(z["historic"], z["bounded"], truth, group)
            stats["replay_differences"] = int((z["historic"] != z["base"]).sum())
        report["panels"][part] = dict(native=stats, direct=direct, diagnoses=diagnoses)
        report["cost"][part] = cost
    report["eligible"] = bool(
        report["panels"]["fresh"]["native"]["bounded"]["gain"] >= 0.05
        and all(
            report["panels"][p]["native"]["bounded"]["loss"] == 0
            for p in ["fresh", "learned", "old"]
        )
    )
    return report


if __name__ == "__main__":
    p, f, *a = map(Path, sys.argv[1:])
    print(
        json.dumps(
            {m: score(p, f, a[0] if a else None, m) for m in ("qwen", "smol")},
            sort_keys=True,
            indent=1,
            allow_nan=False,
        )
    )
