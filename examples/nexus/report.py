"""Recompute paired effects from local NEXUS logs. No GPU or source dataset needed."""

import argparse, itertools
from pathlib import Path
import numpy as np
from origami.evolve.nexus import _read, _atomic, digest, change


def measure(stage, names):
    return np.asarray([stage["test"][k]["flags"] for k in names], dtype=bool)


def summary(stages, names, order, guard):
    matrix = np.stack([measure(v, names) for v in stages])
    protected = np.asarray([s[guard]["flags"] for s in stages], dtype=bool)
    after = []
    retained = []
    final = matrix[-1]
    for i, k in enumerate(order, 1):
        j = names.index(k)
        curve = matrix[i:, j]
        lost = curve[0] & ~curve.all(axis=0)
        acquired = curve[0] & ~matrix[0, j]
        after.append(
            dict(
                name=k,
                first=int(curve[0].sum()),
                new=int(acquired.sum()),
                final=int(curve[-1].sum()),
                peak=int(curve.sum(1).max()),
                ever_lost=int(lost.sum()),
                new_ever_lost=int((acquired & lost).sum()),
                new_final_lost=int((acquired & ~curve[-1]).sum()),
                **change(curve[0], curve[-1]),
            )
        )
        if i < len(order):
            retained.append(float(curve[-1].mean() - curve[0].mean()))
    return dict(
        change=change(matrix[0], final),
        counts=matrix.sum(2).tolist(),
        total=matrix.sum((1, 2)).tolist(),
        pairs=final.reshape(len(names), -1, 2).all(axis=2).sum(1).tolist(),
        gained_skills=int((matrix[-1].sum(1) > matrix[0].sum(1)).sum()),
        guard=change(protected[0], protected[-1]),
        guard_curve=protected.sum(1).tolist(),
        guard_ever_lost=int((protected[0] & ~protected.all(0)).sum()),
        acquired=after,
        new=sum(x["new"] for x in after),
        new_final_lost=sum(x["new_final_lost"] for x in after),
        new_ever_lost=sum(x["new_ever_lost"] for x in after),
        bwt=(float(np.mean(retained)) if retained else None),
    )


def attribution(data, arm, other):
    left = np.array([data[f"{i}-{arm}"]["counts"][-1] for i in (0, 1)])
    right = np.array([data[f"{i}-{other}"]["counts"][-1] for i in (0, 1)])
    gap = (left - right) * 100 / 32
    effects = gap.mean(axis=0)
    rng = np.random.default_rng(124)
    boot = rng.choice(effects, (20000, len(effects)), replace=True).mean(1)
    perm = (
        np.array(list(itertools.product((-1, 1), repeat=len(effects))))
        @ effects
        / len(effects)
    )
    return dict(
        delta_by_order=gap.mean(1).tolist(),
        mean=float(effects.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        skill_means=effects.tolist(),
        signflip_two_sided=float(np.mean(np.abs(perm) >= abs(effects.mean()) - 1e-9)),
    )


def report(root):
    lock = _read(root / "locked.json")
    complete = _read(root / "complete.json")
    audit = _read(root / "audit.json")
    names = audit["names"]
    scores = {}
    live = {}
    home = root / "live"

    def fetch(key):
        rec = _read(home / f"{key}.json")
        if rec["study"] != digest(lock) or rec["audit"] != digest(audit):
            raise ValueError("Unbound generation record")
        return rec

    base = fetch("base")
    for key, sha in lock["decisions"].items():
        j = _read(root / key / "journal.json")
        c = _read(root / key / "curve.json")
        if digest(j) != sha or c["binding"] != sha or len(c["curve"]) != len(names):
            raise ValueError("Unbound trajectory")
        order = [x["name"] for x in j["history"]]
        stats = summary([audit["origin"]] + c["curve"], names, order, "control")
        scores[key] = {
            **stats,
            "seconds": sum(e["seconds"] for e in j["history"]),
            "selections": [e["selection"] for e in j["history"]],
        }
        if key.endswith("-nexus"):
            stages = [base]
            for i, event in enumerate(j["history"], 1):
                stages.append(fetch(f"{key}-{i}") if event["accepted"] else stages[-1])
            live[key] = summary(stages, names, order, "copy_sum")
            live[key]["cache_disagreements"] = [
                int((measure(l, names) != measure(v, names)).sum())
                for l, v in zip(stages, [audit["origin"]] + c["curve"], strict=True)
            ]
    for key in ("base", "0-projected", "1-projected", "four", "stock"):
        if key == "stock" and not (home / "stock.json").exists():
            continue
        ob = fetch(key)
        live[key] = summary([base, ob], names, [], "copy_sum")
        live[key].update(
            seconds=ob["seconds"], positions=ob["work"]["generate_positions"]
        )
    for key in ("0-nexus", "1-nexus"):
        obs = fetch(f"{key}-6")
        live[key].update(
            seconds=obs["seconds"], positions=obs["work"]["generate_positions"]
        )
    pairs = {}
    for arm, other in [
        ("adaptive", "ablated"),
        ("adaptive", "shuffled"),
        ("adaptive", "unpaired"),
        ("inherit", "current"),
        ("nexus", "projected"),
    ]:
        pairs[arm + "-" + other] = attribution(scores, arm, other)
    stock = None
    if "stock" in live:
        primary = fetch("0-nexus-6")
        stock = fetch("stock")
        stock = bool(
            primary["test"] == stock["test"]
            and primary["copy_sum"] == stock["copy_sum"]
        )
    outputs = dict(
        names=names,
        evidence=complete,
        cached=scores,
        paired=pairs,
        live=live,
        matches_export=stock,
        study=digest(lock),
    )
    _atomic(root / "results.json", outputs)
    for k, s in live.items():
        print(
            k,
            s["total"],
            s["pairs"],
            s["guard_curve"],
            s["new"],
            s["new_ever_lost"],
            s["new_final_lost"],
        )
    for k, c in pairs.items():
        print(k, c["delta_by_order"], c["interval"], c["signflip_two_sided"])
    print("Ordinary model matches primary outputs", stock)
    return outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    report(p.parse_args().out)
