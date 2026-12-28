"""Consolidate a copy of the v10 progressive ledger. Never load external labels here."""

import argparse, sys, json, hashlib
from pathlib import Path
from functools import partial
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "progressive"))
from course import bind, compare
from prepare import save
from origami.unified.balance import POLICIES


def load(path):
    return json.loads(path.read_bytes())


def study(model, root, policy, seed, backend):
    locks = load(root / "panels.lock")
    for k in ("course.json", "wave1.json", "wave2.json"):
        if hashlib.sha256((root / k).read_bytes()).hexdigest() != locks[k]:
            raise ValueError("Changed study inputs")
    m, j, _ = bind(model, root, "evolve", backend)
    run = m.open_run(j)
    parent = None
    for stage in (1, 2):
        start = perf_counter()
        data = load(root / f"wave{stage}.json")
        settings = dict(
            policy=policy,
            seed=seed + stage - 1,
            epochs=3,
            max_updates=36,
            lr=0.00030,
            min_pairs=0.5,
            seconds=1200,
            version="course-1",
            checkers={k: partial(compare, k) for k in data["teach"]},
        )
        directory = root / f"{policy}-{seed}-{stage}"
        path = directory / "outcome.json"
        if not path.exists():
            print("starting", policy, seed, stage, flush=True)
            result = run.consolidate(**data, **settings, parent=parent)
            report = result.report
            directory.mkdir(exist_ok=True)
            digest = (
                result.save_verified(directory / "bundle") if result.passed else None
            )
            if backend == "mlx":
                import mlx.core as mx

                peak = mx.get_peak_memory()
            else:
                peak = None
            save(
                path,
                dict(
                    result=report,
                    bundle=digest,
                    seconds=perf_counter() - start,
                    peak=peak,
                ),
            )
        event = load(path)
        data = event["result"]
        if event["bundle"]:
            parent = (directory / "bundle", event["bundle"])
        print(
            policy,
            seed,
            stage,
            "selected",
            data["trace"]["selected"],
            "decision",
            data["reasons"],
            "elapsed",
            round(event["seconds"], 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("--seed", type=int, default=811)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    a = p.parse_args()
    study(a.model, a.root, a.policy, a.seed, a.backend)
