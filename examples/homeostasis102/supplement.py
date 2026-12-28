"""Recovery sensitivity run and zero-step engineering check. No outside answers."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter
from panels import load, save, digest
from run import run, bind, compare


def automatic(model, old, root, backend):
    t = perf_counter()
    for f, h in load(root / "inputs.lock").items():
        if f != "outside.json" and digest(root / f) != h:
            raise ValueError("Changed study input")
    path = root / "auto"
    path.mkdir()
    m, job, _ = bind(model, root, "evolve", backend)
    course = m.open_run(job)
    data = load(root / "prompts.json")
    parent = (
        old / "continuation/parent",
        load(old / "continuation/refit.json")["digest"],
    )
    result = course.homeostasis(
        **data,
        parent=parent,
        checkers={k: partial(compare, k) for k in data["teach"]},
        version="course-1",
        strategy="auto",
        replay_pairs=4,
        epochs=3,
        seed=1021,
        lr=0.0003,
        max_updates=36,
        seconds=600,
        min_pairs=0.5,
    )
    result.write_report(path / "review.html")
    # A replay of the memory path only. Stop if development takes another path.
    if result.action != "memory" or result.report["total_work"]["updates"] != 0:
        raise RuntimeError(
            "The zero-step replay did not reproduce the expected memory action"
        )
    sha = result.save_engram(path / "memory.json")
    save(
        path / "record.json",
        dict(
            hash=result.sha256,
            result=result.report,
            bundle=None,
            memory=sha,
            seconds=perf_counter() - t,
        ),
    )
    print(
        "Automatic choice",
        result.action,
        "updates",
        result.report["total_work"]["updates"],
        "seconds",
        round(perf_counter() - t, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "old", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("test", choices=("auto", "recovery"))
    p.add_argument("--backend", choices=("hf", "mlx"), default="mlx")
    a = p.parse_args()
    if a.test == "recovery":
        run(a.model, a.old, a.root, "recovery", a.backend)
    else:
        automatic(a.model, a.old, a.root, a.backend)
