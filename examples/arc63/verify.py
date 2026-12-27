"""Refit isolated policies with the public API. No training decisions use audit labels."""

import argparse, json
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from origami import AdaptiveConsolidation
from origami.evolve.job import _load, _commit
from score import cells, check, require
from run import labels, STEPS


def run(data, runs, models, strategy):
    dest = runs / f"isolated-{strategy}.json"
    require(not dest.exists(), "Use a fresh output path")
    pool = check(data, runs)["lessons"]
    panel = json.loads((data / "external.json").read_bytes())
    rng = np.random.default_rng(63435)
    perm = {k: rng.permutation(40) for k in panel}
    prompts = {k: [v[i // 2][i % 2] for i in perm[k]] for k, v in panel.items()}
    timings = []
    for model, seed, cell in cells():
        folder = runs / cell
        external = _load(folder / "audit.json")["stages"]
        for b, order in enumerate(_load(folder / "done.json")["order"]):
            with AdaptiveConsolidation(
                models[model], backend="mlx", seed=seed, strategy=strategy, steps=STEPS
            ) as r:
                for j, k in enumerate(order):
                    lesson = pool[k]
                    t = clock()
                    report = r.teach(
                        lesson["teach"],
                        calibrate=lesson["calibrate"],
                        checks=lesson["checks"],
                        verify=labels(lesson),
                    )
                    fit = clock() - t
                    if strategy == "memory":
                        require(not report["attempts"], "Unexpected training")
                    rec = _load(folder / f"{b}-{j}.json")["arc"]["policies"][strategy]
                    action = rec["action"]["choice"] if rec["action"] else "preserve"
                    require(report["action"] == action, "Changed promotion")
                    for task in order[: j + 1]:
                        t = clock()
                        score = r.predict(prompts[task], trace=True)["margin"]
                        serving = clock() - t
                        z = np.array(score)[np.argsort(perm[task])]
                        saved = np.array(external[b][j][task]["margins"][strategy])
                        require(np.array_equal(z >= 0, saved >= 0), "Changed answer")
                        if task == k:
                            timings.append(
                                dict(
                                    model=model,
                                    seed=seed,
                                    task=task,
                                    fit=fit,
                                    serve=serving,
                                )
                            )
                first = order[0]
                pinned = r.predict(prompts[first], trace=True, version=1)
                predicted = np.array(pinned["margin"])[np.argsort(perm[first])]
                require(
                    np.array_equal(
                        predicted >= 0,
                        np.array(external[b][0][first]["margins"][strategy]) >= 0,
                    ),
                    "Changed pinned answer",
                )
                require(r.version == len(order), "Pin changed current state")
        print("Verified", cell, flush=True)
    _commit(
        dest,
        dict(
            events=timings,
            fit=sum(v["fit"] for v in timings),
            serve=sum(v["serve"] for v in timings),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("qwen")
    p.add_argument("smol")
    p.add_argument(
        "strategy", choices=("adaptive", "lora", "memory", "average", "global", "local")
    )
    a = p.parse_args()
    run(a.data, a.runs, dict(qwen=a.qwen, smol=a.smol), a.strategy)
