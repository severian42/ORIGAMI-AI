"""Fit candidate branches without opening development or benchmark responses."""

import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "invariant"))
from study import load, pack
from origami.evolve import Evolve, format_rows, starter

METHODS = ("augment", "consistency", "worst", "relational")
RATES = (0.00003, 0.00006, 0.00012, 0.00024)
SEED = 3201
STEPS = 24


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)


def args(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", required=True, choices=("q3", "s3"))
    return p.parse_args()


def fit(a):
    from panel import Bank, config, fit as learn, prompt

    start = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)

    def open_model(m, rate):
        return Evolve(
            a.model, backend="mlx", config=config(SEED, m, rate, STEPS), max_weight_gb=8
        )

    with open_model(METHODS[0], RATES[0]) as e:
        rows = format_rows(load(a.data, "train"), render=lambda *x: prompt(a.arch, *x))
        if len(rows) != 384:
            raise ValueError("Unexpected train panel")
        lessons, anchors = pack(e, rows), pack(e, starter()["anchors"])
        teacher = e._teacher(anchors)
        bank = Bank(e)
        bank.fill(e, lessons, anchors)
    trials = [(m, i) for m in METHODS for i in range(len(RATES))]
    random.Random(SEED).shuffle(trials)
    setup = time.perf_counter() - start
    log = {}
    for m, i in trials:
        t = time.perf_counter()
        name = f"{m}-{i}"
        with open_model(m, RATES[i]) as e:
            meta, state = learn(e, (bank, lessons, anchors, teacher))
        if (
            meta["stats"]["formats"]["distinct"] != 192
            or meta["work"]["updates"] != STEPS
        ):
            raise ArithmeticError("Incomplete teaching exposure")
        path = a.out / (name + ".npz")
        np.savez(path, **state)
        meta.update(model=bank.model, sha256=sha(path), wall=time.perf_counter() - t)
        save(a.out / (name + ".json"), meta)
        log[name] = sha(a.out / (name + ".json"))
        print(name, round(time.perf_counter() - start, 1), flush=True)
    save(
        a.out / "fit.json",
        dict(
            model=bank.model,
            arch=a.arch,
            inputs=sha(a.data / "hashes.json"),
            setup=setup,
            seconds=time.perf_counter() - start,
            checks=bank.checks,
            prefix_positions=bank.positions,
            log=log,
        ),
    )


if __name__ == "__main__":
    fit(args(__doc__))
