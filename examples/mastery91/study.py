"""Train one arm privately and verify all decisions before any external audit."""

import argparse
import json
import time
from pathlib import Path

from course import lesson
from origami import LearningRuntime
from origami import RelationalMasteryGate


def campaign(model, path, backend, mode, reverse):
    job = lesson(reverse=reverse)
    run = LearningRuntime(
        model,
        directory=path,
        backend=backend,
        history=mode,
        mastery=RelationalMasteryGate(minimum=0.5),
    )
    return run, job


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("run", type=Path)
    p.add_argument("--backend", choices=["mlx", "hf", "auto"], default="auto")
    p.add_argument(
        "--history",
        choices=["reset", "foundation", "weights", "mastery"],
        required=True,
    )
    p.add_argument("--reverse", action="store_true")
    return p


if __name__ == "__main__":
    start = time.perf_counter()
    p = arguments()
    a = p.parse_args()
    if a.run.exists():
        p.error("Use a new private path for a timed arm")
    runtime, job = campaign(a.model, a.run, a.backend, a.history, a.reverse)

    def log(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    view = runtime.learn(job, progress=log)
    duration = time.perf_counter() - start
    verified = runtime.verify(job)
    if len(verified) != 9 or sum(x["work"]["updates"] for x in view["lessons"]) != 864:
        raise RuntimeError("Training budget or replay mismatch")
    log(dict(seconds=duration, skills=verified, active=list(view["active"])))
