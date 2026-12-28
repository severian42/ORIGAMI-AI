"""Control for inheritance when the first update actually qualified."""

import argparse
from functools import partial
from pathlib import Path

from score import outcomes
from study import load, bind, compare, save, POLICIES


def control(model, root, backend):
    course, job, _ = bind(model, root, "evolve", backend)
    run = course.open_run(job)
    panel = load(root / "wave2.json")
    paths = {}
    for policy in POLICIES:
        if not load(root / f"{policy}-811-1" / "outcome.json")["bundle"]:
            continue
        second = load(root / f"{policy}-811-2" / "outcome.json")["result"]
        path = root / f"no-inheritance-{policy}.json"
        if not path.exists():
            result = run.consolidate(
                **panel,
                checkers={k: partial(compare, k) for k in panel["teach"]},
                version="course-1",
                policy=policy,
                seed=812,
                max_updates=36,
            )
            save(path, result.report)
        reset = load(path)
        if (
            reset["lineage"]
            or not second["lineage"]
            or reset["initial"] == second["initial"]
        ):
            raise ValueError("Wrong ancestry")
        if (
            reset["input_hash"] != second["input_hash"]
            or reset["reference"] != load(root / "initial.json")["main"]
        ):
            raise ValueError("Unexpected change of data or receiver")
        for a, b in zip(
            reset["trace"]["rounds"], second["trace"]["rounds"], strict=True
        ):
            if [step["batch"] for step in a["steps"]] != [
                step["batch"] for step in b["steps"]
            ]:
                raise ValueError("Changed work")
        paths[policy] = (reset, second)
    key = load(root / "answers.json")
    result = {}
    for policy, (reset, second) in paths.items():
        result[policy] = dict(
            epochs=[r["trace"]["selected"] for r in (reset, second)],
            elapsed=reset["elapsed"],
            inherited_against_reset=outcomes(
                key, second["observation"], reset["observation"]
            ),
        )
    save(root / "inheritance-control.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    a = p.parse_args()
    control(a.model, a.root, a.backend)
