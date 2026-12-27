"""Run a private training campaign. Evaluation happens separately after restart."""

import argparse, json, time
from pathlib import Path
from course import lesson
from origami import LearningRuntime


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--history", choices=["reset", "experience", "weights", "both"], default="both"
    )
    p.add_argument("--backend", choices=["mlx", "hf", "auto"], default="auto")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--pause-after", type=int)
    a = p.parse_args()
    t = time.perf_counter()
    course = lesson(a.seed, a.reverse, a.pilot)
    engine = LearningRuntime(
        a.model, directory=a.out, backend=a.backend, history=a.history
    )
    if a.inspect:
        print(engine.inspect(course))
        return
    log = lambda entry: print(json.dumps(entry), flush=True)
    report = engine.learn(course, pause_after=a.pause_after, progress=log)
    log(
        dict(
            seconds=time.perf_counter() - t,
            active=list(report["active"]),
            completed=len(report["lessons"]),
        )
    )


if __name__ == "__main__":
    main()
