"""Offline reproduction. The destination must be new. Keep the run directory private."""

import argparse
from pathlib import Path
import random
from time import perf_counter

from origami.evolve import RecursiveLearner, Strategy
from skills import DEVELOP, TRANSFER, make

ARMS = ("learned", "fixed", "initial", "uncertainty", "frozen", "blind", "random")


def run(model, out, backend):
    started = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    sources = [make(skill) for skill in DEVELOP]
    RecursiveLearner.fit(
        model, sources, out=out / "sources", backend=backend, progress=print
    )
    learner = RecursiveLearner.load(out / "sources/recipe.json")
    for i, skill in enumerate(TRANSFER):
        task, space = make(skill)
        for seed in (42, 73):
            order = list(ARMS)
            random.Random(100 * i + seed).shuffle(order)
            for arm in order:
                dest = out / f"{i}-{seed}-{arm}"
                kw = dict(backend=backend, out=dest)
                if arm == "blind":
                    r = learner.strategy
                    blind = Strategy(
                        (0, 0, r.weights[2], r.weights[3], 0),
                        r.counterfactual,
                        r.rehearsal,
                    )
                    task.run(
                        model,
                        mode="inquiry",
                        budget=2,
                        inquiry=space.inquiry(blind),
                        settings={"seed": seed},
                        records=True,
                        **kw,
                    )
                elif arm == "random":
                    task.run(
                        model,
                        mode="random",
                        budget=2,
                        settings={"seed": seed, **learner.strategy.settings()},
                        records=True,
                        **kw,
                    )
                else:
                    learner.run(
                        model,
                        task,
                        space,
                        seed=seed,
                        control=None if arm == "learned" else arm,
                        **kw,
                    )
                task.verify_run(dest)
                print(dest.name, round(perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--backend", default="auto")
    args = p.parse_args()
    run(args.model, args.out, args.backend)
