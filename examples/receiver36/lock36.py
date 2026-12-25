"""Validate trajectory accounting and bind every receiver before decoding."""

from panel36 import read, write, panel, digest, TASKS, SEEDS, ARCH
from origami.evolve import ReceiverFrame, ReceiverPolicy
from origami.evolve.receiver import _fit
from pathlib import Path
import time, argparse
import numpy as np

RULES = (
    "adaptive",
    "conventional",
    "interaction",
    "no_residual",
    "ungated",
    "shifted",
    "plain",
    "pool",
    "preserve",
    "frozen",
    "early",
)


def frames(folder, data, seed):
    spec = panel(data, "run")
    cases = spec["train"] + spec["dev"]
    s = read(folder / "setup.json")
    if read(folder / "done.json") != [
        s["profile"],
        seed,
        digest(data / "run.json"),
        False,
    ]:
        raise ValueError("Stale model, split or seed")
    epochs = [4, 16, 32] if spec["task"] == "paths" else [1, 4, 8]
    if (
        s["epochs"] != epochs
        or s["seed"] != seed
        or s["task"] != spec["task"]
        or len(s["anchors"]) != 44
    ):
        raise ValueError("Unexpected settings")
    parent = None
    out = []
    cost = []
    spent = s["setup"] + s["prefill"]
    positions = s["positions"] + s["guard_positions"]
    last = 0
    for epoch in [0, *epochs]:
        f = read(folder / f"{epoch}.json")
        if (
            f["updates"] != 8 * epoch
            or f["epoch"] != epoch
            or len(f["trace"]) != epoch - last
            or f["positions"]
            != s["width"] * (128 * (epoch - last) + 512) + s["guard_positions"]
        ):
            raise ValueError("Wrong amount of work")
        if epoch and f["sha"] != digest(folder / f"{epoch}.npz"):
            raise ValueError("Changed model delta")
        if epoch == 0 and f["checkpoint"] != s["initial"]:
            raise ValueError("Wrong base")
        for t in f["trace"]:
            if (
                sorted(t["order"]) != list(range(64))
                or len(t["loss"]) != 8
                or not np.isfinite(t["loss"]).all()
                or not np.isfinite(t["relative"])
            ):
                raise ValueError("Invalid sweep")
        if [len(a) for a in s["anchors"]] != [len(a) for a in f["anchors"]]:
            raise ValueError("Missing protected case")
        guards = {
            f"old-{i}": x == y
            for i, (x, y) in enumerate(zip(f["anchors"], s["anchors"]))
        }
        out.append(
            ReceiverFrame(
                f["checkpoint"],
                [r["id"] for r in cases],
                [r["y"] for r in cases],
                f["z"],
                guards,
                epoch * 8,
                parent,
            )
        )
        parent = f["checkpoint"]
        spent += f["seconds"]
        positions += f["positions"]
        cost.append(
            dict(
                epoch=epoch,
                sha=f["sha"],
                seconds=spent,
                positions=positions,
                checkpoint=parent,
            )
        )
        last = epoch
    return out, cost


def select(fs, cost):
    inv = list(reversed(range(fs[0].scores.shape[3])))
    kwargs = dict(calibration_size=64, inverse=inv, trials=fs[1:])
    policies = {}
    for name in RULES:
        p = ReceiverPolicy(
            rule="adaptive" if name == "early" else name,
            sufficient=0.90 if name == "early" else None,
            max_updates=fs[-1].updates,
        )
        start = time.perf_counter()
        r = p.run(fs[0], **kwargs)
        elapsed = time.perf_counter() - start
        p.verify(r, fs[0], trials=fs[1:])
        if (
            name not in ("frozen", "preserve", "pool", "early")
            and r["updates_spent"] != fs[-1].updates
        ):
            raise ValueError("Partial trial")
        policies[name] = dict(receipt=r, seconds=elapsed)
    # Lock one dev leader per action for retrospective regret. Never fit on test labels.
    actions = {}
    for action in ("preserve", "calibrate", "train"):
        eligible = [
            r
            for r in policies["adaptive"]["receipt"]["results"]
            if r["action"] == action and not r["lost"]
        ]
        if not eligible:
            continue
        row = max(eligible, key=lambda r: (r["items"], r["pairs"]))
        f = next(f for f in fs if f.updates == row["updates"])
        weights = _fit(
            row["method"], f.scores[:64, row["form"]], f.targets[:64], np.array(inv)
        )
        actions[action] = dict(choice=row, weights=weights, inverse=inv)
    return dict(policies=policies, actions=actions, cost=cost)


def selections(job):
    plans = {k: v["receipt"] for k, v in job["policies"].items()}
    plans.update({"best_" + k: v for k, v in job["actions"].items()})
    return plans


def build(root):
    out = {}
    for model in ARCH:
        out[model] = {}
        for task in TASKS:
            out[model][task] = {}
            for seed in SEEDS:
                fs, cost = frames(
                    root / model / task / str(seed), root / "cases" / task, seed
                )
                out[model][task][str(seed)] = select(fs, cost)
    return out


def load(root):
    if digest(root / "choices.json") != read(root / "seal.json")["sha"]:
        raise ValueError("Decision seal changed")
    return read(root / "choices.json")


def stable(d):
    for a in d.values():
        for t in a.values():
            for job in t.values():
                for p in job["policies"].values():
                    p.pop("seconds")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    d = build(a.root)
    if a.verify:
        if stable(load(a.root)) != stable(d):
            raise ValueError("Decision changed")
    else:
        path = a.root / "choices.json"
        write(path, d)
        write(a.root / "seal.json", dict(sha=digest(path)))
    print("Validated", len(ARCH) * len(TASKS) * len(SEEDS), "training trajectories")
