"""Lock development choices before evaluating on unfamiliar four-lesson streams."""

from __future__ import annotations
import argparse, json, random, hashlib
from pathlib import Path
from importlib.metadata import version
from time import perf_counter as clock
import numpy as np
from origami import InvariantMemory
from data import save

FAMILIES = ("bank", "clinc", "rules")
BASES = ("uniform", "central", "full", "distill")
TUNED = (*BASES, "invariant")
RUNS = (
    *TUNED,
    "boundary",
    "boundary_distill",
    "random_pair",
    "shuffle",
    "open_sequential",
    "open_uniform",
    "open_invariant",
)
STEPS = 24
RATES = (0.00045, 0.0015)
SEEDS = (6701, 6702)


def read(p):
    return json.loads(p.read_text())


def key(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reset(m, policy, seed, lr, steps):
    while m.version:
        m.rollback()
    assert not m._states and not m._events
    m._binding.update(
        mode=policy.removeprefix("open_"),
        gate=not policy.startswith("open_"),
        seed=seed,
        lr=lr,
        steps=steps,
        strength=0.1 if policy == "distill" else 0.25,
    )


def checks_and_data(m, src, order):
    lessons = [src[i] for i in order]
    table = {
        x: y
        for r in lessons
        for pair in r["pairs"] + r["checks"]
        for x, y in zip(pair, m.labels)
    }
    assert len(table) == 128

    def verify(x, y):
        return table[x] == y

    return lessons, verify


def prep(m, path, name, order, source):
    raw = read(path / (name + "-audit.json"))
    flat = [x for i in order for pair in raw[i] for x in pair]
    seen = set()
    m._r._tokens([x for r in source for p in r["pairs"] + r["checks"] for x in p], seen)
    t = clock()
    data = m._reader.encode(flat, seen)
    base = m._reader.predict(data, m._initial)
    return data, dict(inputs=key(flat), base=base.tolist(), audit_setup=clock() - t)


def fit(m, pol, lr, seed, src, order, steps=STEPS):
    reset(m, pol, seed, lr, steps)
    lessons, verify = checks_and_data(m, src, order)
    s = clock()
    reports = []
    for r in lessons:
        report = m.teach(
            r["pairs"], checks=r["checks"], verify=verify, edges=r["edges"]
        )
        report["elapsed"] = clock() - s
        reports.append(report)
    t = clock() - s
    return dict(
        mode=pol,
        seed=seed,
        order=order,
        lr=lr,
        steps=steps,
        stages=reports,
        elapsed=t,
        capture=sum(l.get("seconds", 0) for l in lessons),
        extra_reads=sum(l.get("capture", {}).get("spent", 0) for l in lessons),
    )


def audit(m, test, run):
    t = clock()
    scores = [m._reader.predict(test, m._weights(i + 1)).tolist() for i in range(4)]
    return dict(**run, audit=scores, audit_seconds=clock() - t)


def quality(run):
    final = np.asarray(run["audit"][-1]).reshape(4, 20, 2) * [1, -1] > 0
    return (int(final.all(axis=-1).sum()), int(final.sum()))


def dev(m, src, target):
    # Optimizer and model caches are warmed once per session.
    by = {mode: {rate: [] for rate in RATES} for mode in TUNED}
    for family in FAMILIES:
        name = family + "0"
        data = read(src / (name + ".json"))
        test, base = prep(m, src, name, [0, 1, 2, 3], data)
        runs = []
        for mode in TUNED:
            for rate in RATES:
                r = audit(m, test, fit(m, mode, rate, 6700, data, [0, 1, 2, 3]))
                by[mode][rate].append(quality(r))
                runs.append(r)
        save(target / (name + ".json"), dict(base=base, runs=runs))
        print(
            "development", family, round(sum(r["elapsed"] for r in runs), 1), flush=True
        )

    def score(k, rate):
        return tuple(map(int, np.sum(by[k][rate], axis=0)))

    choices = {k: max(RATES, key=lambda rate: score(k, rate)) for k in TUNED}
    best = max(BASES, key=lambda k: score(k, choices[k]))
    return dict(
        scores={k: [score(k, r) for r in RATES] for k in TUNED},
        rates=choices,
        rival=best,
    )


def run(phase, panels, dest, qwen, smol):
    src = Path(panels)
    out = Path(dest)
    out.mkdir(exist_ok=True)
    models = {"qwen": qwen, "smol": smol}
    if phase == "test":
        locks = {k: read(out / k / "dev.json") for k in models}
    for name, path in models.items():
        root = out / name
        root.mkdir(exist_ok=True)
        t = clock()
        with InvariantMemory(path, backend="mlx", steps=STEPS) as m:
            setup = clock() - t
            warm = read(src / "rules0.json")
            warmup = fit(m, "uniform", 0.001, 6700, warm, [0, 1, 2, 3], steps=3)
            meta = dict(
                setup=setup,
                warmup=warmup["elapsed"],
                model=m._binding["model"],
                params=m._r._net.fold.count,
                software={k: version(k) for k in ("mlx", "mlx-lm", "numpy")},
            )
            print(name, phase, meta, flush=True)
            if phase == "dev":
                decision = dev(m, src, root)
                save(root / "dev.json", dict(**decision, **meta))
                print(decision, flush=True)
                continue
            lock = locks[name]
            assert lock["model"] == meta["model"]
            for g in range(1, 5):
                for family in FAMILIES:
                    group = family + str(g)
                    data = read(src / (group + ".json"))
                    for seed in SEEDS:
                        order = [0, 1, 2, 3] if seed == SEEDS[0] else [3, 2, 1, 0]
                        test, base = prep(m, src, group, order, data)
                        runs = []
                        todo = list(RUNS)
                        random.Random(
                            seed * 37 + g * 3 + FAMILIES.index(family)
                        ).shuffle(todo)
                        for k in todo:
                            tune = k.removeprefix("open_")
                            rate = lock["rates"][
                                (
                                    tune
                                    if tune in TUNED
                                    else (
                                        "uniform" if tune == "sequential" else "invariant"
                                    )
                                )
                            ]
                            candidate = fit(m, k, rate, seed, data, order)
                            runs.append(audit(m, test, candidate))
                        save(
                            root / f"{group}-{seed}.json",
                            dict(
                                base=base,
                                lock=key(lock),
                                meta=meta,
                                lesson=key(data),
                                runs=runs,
                            ),
                        )
                        print(
                            name,
                            group,
                            seed,
                            "fit",
                            round(sum(x["elapsed"] for x in runs), 2),
                            "audit",
                            round(sum(x["audit_seconds"] for x in runs), 2),
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("phase", "panels", "dest", "qwen", "smol"):
        p.add_argument(arg)
    options = p.parse_args()
    if options.phase not in ("dev", "test"):
        p.error("use dev or test")
    run(**vars(options))
