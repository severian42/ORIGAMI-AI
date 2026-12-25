"""Actually stop unselected pilots. Optionally compare to a locked trajectory replay."""

import argparse
from pathlib import Path
import time
import numpy as np
from catalog import SEEDS, MODES, read, write, digest, panel
from fit import config, Evolve, features, stream
from origami.evolve import StrategyDiscovery, DiscoveryFrame


def live(e, data, output, seed, plan):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    spec = panel(data, "run")
    inputs = features(e, spec)
    initial = e.fold.params
    ids = [r["id"] for r in spec["dev"]]
    targets = inputs[2][len(spec["train"]) :]
    base = DiscoveryFrame(e.fold.identifier(), ids, targets, inputs[-2])

    def trial(mode):
        runner = stream(e, inputs, spec["task"], seed, mode, output / mode)
        parent = base.checkpoint
        saved = initial
        try:
            while True:
                e.fold.assign(saved)
                if e.fold.identifier() != parent:
                    raise ValueError("Cannot resume the selected trial")
                row = next(runner)
                saved = e.fold.params
                f = DiscoveryFrame(
                    row["identifier"],
                    ids,
                    targets,
                    row["z"],
                    parent=parent,
                    block=row["block"],
                    work=row["updates"],
                )
                parent = f.checkpoint
                yield f
        finally:
            runner.close()

    try:
        result = plan.run(base, {k: trial(k) for k in MODES})
    finally:
        e.fold.assign(initial)
    if e.fold.identifier() != base.checkpoint:
        raise RuntimeError("Failed reset")
    return dict(receipt=result, seconds=time.perf_counter() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("arch", choices=["s3", "q3"])
    p.add_argument("panels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--task", choices=["paths", "reviews"], default="paths")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    start = time.perf_counter()
    with Evolve(a.model, backend="mlx", config=config(a.seed), max_weight_gb=8) as e:
        setup = time.perf_counter() - start
        r = live(e, a.panels / a.task, a.out, a.seed, StrategyDiscovery())
    r["setup"] = setup
    write(a.out / "live.json", r)
    if a.compare:
        if (
            digest(a.compare / "locked.json")
            != read(a.compare / "lock-hash.json")["sha256"]
        ):
            raise ValueError("Changed lock")
        ref = read(a.compare / "locked.json")[a.arch][a.task][str(a.seed)][
            "persistent"
        ]["receipt"]
        if r["receipt"] != ref:
            raise ValueError("Live and replay decisions differ")
    print(
        a.arch,
        a.task,
        a.seed,
        r["receipt"]["winner"],
        r["receipt"]["charged"],
        r["seconds"],
    )
