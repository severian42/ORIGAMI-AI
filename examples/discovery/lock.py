"""Run the controller over unlabelled-by-test streams. Seal choices before decoding."""

from catalog import MODES, SEEDS, read, panel, digest, write
from origami.evolve import StrategyDiscovery, DiscoveryFrame
from pathlib import Path
import time, argparse
import numpy as np


def evidence(data, d):
    task = panel(data, "run")
    meta = read(d / "setup.json")
    if meta["run"] != digest(data / "run.json") or meta["seed"] != int(d.name):
        raise ValueError("Run does not match panel")
    keys = [r["id"] for r in task["dev"]]
    y = np.array([r["y"] for r in task["dev"]])
    targets = np.stack([y, len(task["vocab"]) - 1 - y], 1)
    base = DiscoveryFrame(meta["initial"], keys, targets, meta["base"])
    epochs = 4 if task["task"] == "paths" else 1

    def source(mode, steps, timing):
        parent = meta["initial"]
        for i in range(1, steps + 1):
            p = d / mode
            rec = read(p / f"{i}.json")
            if (
                rec["block"] != i
                or rec["initial"] != meta["initial"]
                or rec["profile"] != meta["profile"]
                or rec["seed"] != meta["seed"]
                or rec["task"] != task["task"]
                or rec["mode"] != mode
                or rec["updates"] != 8 * epochs
                or len(rec["visits"]) != epochs
                or rec["positions"] != meta["width"] * (epochs * 256 + 2 * len(y))
            ):
                raise ValueError("Mismatched block")
            for visit in rec["visits"]:
                if (
                    len(visit["order"]) != 64
                    or len(visit["objective"]) != 8
                    or not set(visit["order"]) <= set(range(64))
                    or (mode != "active" and len(set(visit["order"])) != 64)
                ):
                    raise ValueError("Mismatched presentations")
            timing.append(rec["seconds"])
            yield DiscoveryFrame(
                rec["identifier"],
                keys,
                targets,
                rec["z"],
                parent=parent,
                block=i,
                work=rec["updates"],
            )
            parent = rec["identifier"]

    return meta, base, source


def decide(data, d, strategies, blocks=12, rule="persistent"):
    meta, base, source = evidence(data, d)
    timing = []
    controller = StrategyDiscovery(blocks=blocks, rule=rule)

    def play(times):
        return {mode: source(mode, blocks, times) for mode in strategies}

    start = time.perf_counter()
    result = controller.run(base, play(timing))
    overhead = time.perf_counter() - start
    controller.verify(base, play([]), result)
    if result["unused"] or result["charged"] != blocks * result["work_per_block"]:
        raise ValueError("Short comparison")
    mode = result["winner"]
    block = result["block"]
    sha = None
    if block:
        record = read(d / mode / f"{block}.json")
        sha = digest(d / mode / f"{block}.npz")
        if record["sha256"] != sha or record["identifier"] != result["checkpoint"]:
            raise ValueError("Wrong adapter")
    return dict(
        choice=mode,
        block=block,
        sha256=sha,
        receipt=result,
        fit_seconds=sum(timing),
        decision_seconds=overhead,
        cold_setup=meta["setup"] + meta["seconds"],
    )


def build(panels, root, arch):
    jobs = {}
    for task in ("paths", "reviews"):
        jobs[task] = {}
        for seed in SEEDS:
            d = root / arch / task / str(seed)
            controls = {
                rule: decide(panels / task, d, MODES, rule=rule)
                for rule in ("persistent", "joint", "accuracy", "shifted")
            }
            for mode in MODES:
                controls[mode] = decide(panels / task, d, [mode])
                controls["short_" + mode] = decide(panels / task, d, [mode], 8)
            jobs[task][str(seed)] = controls
    return jobs


def stable(lock):
    return {
        a: {
            t: {
                s: {
                    k: {
                        field: value
                        for field, value in v.items()
                        if field != "decision_seconds"
                    }
                    for k, v in cases.items()
                }
                for s, cases in seeds.items()
            }
            for t, seeds in tasks.items()
        }
        for a, tasks in lock.items()
    }


def seal(panels, root):
    results = {k: build(panels, root, k) for k in ("q3", "s3")}
    for arch, other in (("q3", "s3"), ("s3", "q3")):
        for task, seeds in results[arch].items():
            for seed, cases in seeds.items():
                rival = results[other][task][seed]["persistent"]["choice"]
                cases["swap"] = cases["short_" + rival]
                for rule in ("persistent", "joint", "accuracy", "shifted"):
                    r = cases[rule]
                    if r["sha256"] != cases["short_" + r["choice"]]["sha256"]:
                        raise ValueError("Prefix does not reproduce")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    path = a.root / "locked.json"
    data = seal(a.panels, a.root)
    if a.verify:
        if digest(path) != read(a.root / "lock-hash.json")["sha256"] or stable(
            data
        ) != stable(read(path)):
            raise ValueError("Changed decisions")
    else:
        write(path, data)
        write(a.root / "lock-hash.json", dict(sha256=digest(path)))
    print(
        "Recounted",
        sum(len(t) for a in data.values() for t in a.values()),
        "matched jobs",
    )
