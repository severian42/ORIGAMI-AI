"""Budget-matched paired MLX trials. Research only, no automatic adapter release."""

import argparse, sys, time, random
from pathlib import Path
import numpy as np
from prepare import load, read, write, digest, prompt, V
from origami.evolve import Evolve, EvolveConfig, starter
from origami.evolve.curriculum import curriculum_rows, CurriculumBatches

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "invariant"))
from panel import Bank, fit as learn, pack, advance, chunks
import mlx.core as mx

METHODS = ("shuffle", "staged", "output", "category", "scrambled", "intrinsic")
RATES = (0.00012, 0.0004)
SEEDS = (89, 97)
STEPS = 48
WRONG = {k: V[v] for k, v in zip(V, "497826153")}
EXTRA = ("logitpath", "path")


def cfg(m, seed, lr, steps):
    return EvolveConfig(
        seed=seed,
        steps=steps,
        batch=16,
        tokens=6,
        rounds=1,
        depth=2,
        rank=8,
        lr=lr,
        rehearsal="paired",
        curriculum={
            "scrambled": "intrinsic",
            "logitpath": "output",
            "path": "intrinsic",
        }.get(m, m),
        candidates=0,
        stop="eos",
        step_projection=True,
    )


def fit(a, seed, trials, steps):
    extension = all(m in EXTRA for m, i in trials)
    root = a.out / ("33sum" if extension else str(seed))
    root.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()

    def open_model(m, i):
        return Evolve(
            a.model,
            backend="mlx",
            config=cfg(m, seed, RATES[i], steps),
            max_weight_gb=8,
        )

    with open_model("staged", 0) as e:
        rows = [
            dict(
                prompt=prompt(r["text"], a.arch),
                answer=r["answer"],
                pair=r["pair"],
                stage=r["stage"],
            )
            for r in load(a.data, "train")
        ]
        lessons, wrong = [pack(e, curriculum_rows(rows, v)) for v in [V, WRONG]]
        paths = pack(
            e,
            curriculum_rows(
                [
                    dict(r, path=list(src["path"]))
                    for r, src in zip(rows, load(a.data, "train"), strict=True)
                ],
                V,
            ),
        )
        if len(lessons) != 128 or any(len(r[1]) != 2 for p in lessons for r in p):
            raise ValueError("Need single tokens")
        anchors = pack(e, starter()["anchors"])
        teacher = e._teacher(anchors)
        bank = Bank(e)
        for m in ("staged",) if extension else ("shuffle", "staged"):
            plan = CurriculumBatches(
                lessons,
                cfg(m, seed, RATES[0], steps),
                random.Random(random.Random(seed).getrandbits(64)),
            )
            for items in anchors + [plan.draw()[0] for _ in range(steps)]:
                key = bank.key(items)
                if key not in bank.store:
                    bank.store[key] = bank.prefix(e, items)
            bank.verify(e, items, bank.forward(e, items)[0])
    setup = time.perf_counter() - start
    log = {}
    random.Random(seed).shuffle(trials)
    for m, i in trials:
        t = time.perf_counter()
        name = f"{m}-{i}"
        with open_model(m, i) as e:
            meta, state = learn(
                e,
                (
                    bank,
                    wrong if m == "scrambled" else paths if m in EXTRA else lessons,
                    anchors,
                    teacher,
                ),
            )
        count = meta["stats"]["curriculum"]["distinct"]
        if count != min(steps * 8, 128) or meta["work"]["updates"] != steps:
            raise ArithmeticError("Incomplete fit")
        path = root / (name + ".npz")
        np.savez(path, **state)
        meta.update(model=bank.model, sha256=digest(path), wall=time.perf_counter() - t)
        write(root / (name + ".json"), meta)
        log[name] = digest(root / (name + ".json"))
        print(seed, name, round(time.perf_counter() - start, 2), flush=True)
    write(
        root / "fit.json",
        dict(
            model=bank.model,
            arch=a.arch,
            inputs=digest(a.data / "manifest.json"),
            setup=setup,
            seconds=time.perf_counter() - start,
            checks=bank.checks,
            prefix_positions=bank.positions,
            log=log,
        ),
    )


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", required=True, choices=("q3", "s3"))
    p.add_argument("--phase", required=True, choices=("smoke", "fit", "select", "test"))
    return p.parse_args()


if __name__ == "__main__":
    a = args()
    if a.phase == "select" and not (a.out / "33sum/fit.json").exists():
        fit(a, 33, [(m, i) for m in EXTRA for i in range(2)], STEPS)
    if a.phase in ("smoke", "fit"):
        smoke = a.phase == "smoke"
        fit(
            a,
            33,
            [(m, i) for m in METHODS for i in range(1 if smoke else 2)],
            2 if smoke else STEPS,
        )
    else:
        from assess import evaluate

        evaluate(a)
