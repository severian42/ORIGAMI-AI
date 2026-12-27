"""Secondary sensitivity to total elapsed time. Use an empty private output folder."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from origami import DynamicEngram
from origami.evolve.job import _commit, _key, _load
from score import binary, flags, both, native_predict, params, require
from study import CAP, RATES, SEEDS, digest, fit_native, flatten, schedule, verify

STEPS = {"qwen": 12, "smol": 15}


def cells():
    for seed in SEEDS:
        for name in STEPS:
            yield seed, name, f"{name}-{seed}"


def train(models, data, out):
    pool = json.loads((data / "lessons.json").read_bytes())
    out.mkdir(mode=0o700, parents=True)
    for seed, name, cell in cells():
        path = out / cell
        path.mkdir(mode=0o700)
        start = clock()
        files = {}
        with DynamicEngram(models[name], backend="mlx") as r:
            setup = clock() - start
            baseline = r._net.fold.identifier()
            for b, order in enumerate(schedule(seed)):
                folder = path / str(b)
                folder.mkdir(mode=0o700)
                learn, dev = [], []
                active = dict.fromkeys(RATES)
                for j, lesson in enumerate(order):
                    s = pool[lesson]
                    old = len(dev)
                    learn += flatten(s["teach"])
                    dev += flatten(s["checks"])
                    keys = list(RATES)
                    random.Random(seed + sum(map(ord, lesson))).shuffle(keys)
                    events = {}
                    for k in keys:
                        t = clock()
                        verify(s)
                        active[k], _, report = fit_native(
                            r,
                            k,
                            learn,
                            dev,
                            active[k],
                            old,
                            seed + j,
                            t,
                            (8, STEPS[name]),
                        )
                        report["actual"] = clock() - t
                        require(
                            report["actual"] <= CAP
                            and report["work"]["updates"] == 2 * STEPS[name],
                            "Partial fit",
                        )
                        if report["accepted"]:
                            file = folder / f"{j}-{k}-kept.npz"
                            np.savez(
                                file, **{a: np.array(v) for a, v in active[k].items()}
                            )
                            files[str(file.relative_to(path))] = digest(file)
                        events[k] = report
                    stage = folder / f"stage-{j}.json"
                    _commit(stage, events)
                    files[str(stage.relative_to(path))] = digest(stage)
                require(baseline == r._net.fold.identifier(), "Base changed")
            _commit(
                path / "done.json",
                dict(
                    inputs=_key(pool),
                    model=r._binding,
                    files=files,
                    steps=STEPS[name],
                    setup=setup,
                    seconds=clock() - start,
                ),
            )
        print("Locked", cell, flush=True)


def score(models, data, out):
    pool = json.loads((data / "lessons.json").read_bytes())
    for seed, name, cell in cells():
        path = out / cell
        record = _load(path / "done.json")
        require(
            _key(pool) == record["inputs"] and record["steps"] == STEPS[name],
            "Inputs changed",
        )
        for file, saved in record["files"].items():
            require(digest(path / file) == saved, "Checkpoint or ledger changed")
    panel = json.loads((data / "sealed.json").read_bytes())
    rng = np.random.default_rng(902)
    perm = {k: rng.permutation(40) for k in panel}
    queries = {k: [flatten(pairs)[i] for i in perm[k]] for k, pairs in panel.items()}
    records = []
    for seed, name, cell in cells():
        path = out / cell
        with DynamicEngram(models[name], backend="mlx") as r:
            require(r._binding == _load(path / "done.json")["model"], "Wrong model")
            seen = set()
            for task, s in pool.items():
                for rows in (s["teach"], s["checks"], panel[task]):
                    r._tokens(flatten(rows), seen)
            for b, order in enumerate(schedule(seed)):
                folder = path / str(b)
                active = dict.fromkeys(RATES)
                for j, task in enumerate(order):
                    events = _load(folder / f"stage-{j}.json")
                    for k, e in events.items():
                        if e["accepted"]:
                            active[k] = params(folder, j, k, "kept")
                        times = {}
                        margins = {}
                        for key in order[: j + 1]:
                            t = clock()
                            z = native_predict(r, k, active[k], queries[key])
                            times[key] = clock() - t
                            binary(z)
                            margins[key] = z[np.argsort(perm[key])].tolist()
                        records.append(
                            dict(
                                key=task,
                                model=name,
                                seed=seed,
                                block=b,
                                method=k,
                                fit=e["actual"],
                                serve=times[task],
                                accepted=e["accepted"],
                                margins=margins,
                            )
                        )
        print("Scored", cell, flush=True)
    _commit(out / "predictions.json", dict(panel=_key(panel), records=records))


def report(out):
    rows = _load(out / "predictions.json")["records"]
    result = {}
    for model in (*STEPS, "all"):
        result[model] = {}
        for k in RATES:
            subset = [
                r for r in rows if r["method"] == k and model in ("all", r["model"])
            ]
            paths = []
            for r in subset:
                key = r["key"]
                seq = [
                    flags(s["margins"][key])
                    for s in subset
                    if (s["model"], s["seed"], s["block"])
                    == (r["model"], r["seed"], r["block"])
                    and key in s["margins"]
                ]
                paths.append(np.stack(seq))
            eligible = [p for p in paths if len(p) > 1]
            result[model][k] = dict(
                accepted=sum(x["accepted"] for x in subset),
                fit=sum(x["fit"] for x in subset),
                serve=sum(x["serve"] for x in subset),
                immediate=sum(int(both(p[0]).sum()) for p in paths),
                final=sum(int(both(p[-1]).sum()) for p in paths),
                correct=sum(int(p[-1].sum()) for p in paths),
                old=sum(int(p[0].sum()) for p in eligible),
                lost=sum(int((p[0] & ~p.all(0)).sum()) for p in eligible),
                end=sum(int((p[0] & ~p[-1]).sum()) for p in eligible),
            )
    _commit(out / "report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in ("qwen", "smol", "data", "out"):
        p.add_argument(f, type=Path)
    a = p.parse_args()
    models = {"qwen": str(a.qwen), "smol": str(a.smol)}
    train(models, a.data, a.out)
    score(models, a.data, a.out)
    report(a.out)
