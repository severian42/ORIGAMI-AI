"""Run one predeclared arm. This process never loads outside answers."""

import argparse, sys
from pathlib import Path
from functools import partial
from time import perf_counter
from panels import load, save, digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "progressive"))
from course import bind, compare

ARMS = ("balanced", "relational", "anchor", "engram", "predict", "full", "no_memory")


def run(model, old, root, arm, backend):
    t = perf_counter()
    for name, h in load(root / "inputs.lock").items():
        if name != "outside.json" and digest(root / name) != h:
            raise ValueError("Changed inputs")
    path = root / arm
    path.mkdir()
    m, job, _ = bind(model, root, "evolve", backend)
    course = m.open_run(job)
    parent = (
        old / "continuation/parent",
        load(old / "continuation/refit.json")["digest"],
    )
    data = load(root / "prompts.json")
    opts = dict(
        parent=parent,
        checkers={k: partial(compare, k) for k in data["teach"]},
        version="course-1",
        replay_pairs=4,
        epochs=3,
        seed=1021,
        lr=0.0003,
        max_updates=36,
        seconds=600,
        min_pairs=0.5,
    )
    print("Starting", arm, flush=True)
    if arm in ("relational", "balanced"):
        result = course.consolidate(**data, policy=arm, **opts)
    else:
        from origami.unified.homeostasis import Homeostasis

        result = course.homeostasis(**data, config=Homeostasis(mode=arm), **opts)
    result.write_report(path / "review.html")
    bundle = result.save_verified(path / "bundle") if result.passed else None
    memory = (
        result.save_engram(path / "memory.json")
        if getattr(result, "memory_passed", False)
        else None
    )
    peak = None
    if backend == "mlx":
        import mlx.core as mx

        peak = mx.get_peak_memory()
    save(
        path / "record.json",
        dict(
            result=result.report,
            hash=result.sha256,
            bundle=bundle,
            memory=memory,
            peak=peak,
            seconds=perf_counter() - t,
        ),
    )
    print(
        arm,
        "qualified",
        result.passed,
        "reasons",
        result.report["reasons"],
        "elapsed",
        round(perf_counter() - t, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "old", "root"):
        p.add_argument(key, type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--backend", choices=("hf", "mlx"), default="mlx")
    a = p.parse_args()
    run(a.model, a.old, a.root, a.arm, a.backend)
