"""Independent follow-up to the prior transient recovery observation."""

from pathlib import Path
from functools import partial
from time import perf_counter
import argparse
from study import (
    ALL,
    bind,
    compare,
    load,
    save,
    inputs,
    parent,
    digest,
    ConsolidationWindows,
)
from origami.unified import Homeostasis


def panels(root, previous):
    data = inputs(root)
    if (
        digest(previous / "prompts.json")
        != load(previous / "inputs.lock")["prompts.json"]
    ):
        raise ValueError("Changed original development rows")
    original = load(previous / "prompts.json")
    if data["teach"] != original["teach"]:
        raise ValueError("Changed teaching rows")
    data["development"] = original["development"]
    return data


def trajectory(report):
    return [(row["step"], row["final_id"]) for row in report["homeostasis"]["segments"]]


def revisit(model, old, previous, root):
    t = perf_counter()
    data = panels(root, previous)
    path = root / "revisit"
    path.mkdir()
    m, job, _ = bind(model, root, "evolve", "mlx")
    out = m.open_run(job).homeostasis(
        **data,
        parent=parent(old),
        version="course-1",
        checkers={k: partial(compare, k) for k in ALL},
        config=Homeostasis(mode="recovery"),
        windows=ConsolidationWindows(),
        epochs=3,
        replay_pairs=4,
        seed=1021,
        max_updates=36,
        seconds=600,
    )
    prior = load(previous / "recovery/record.json")["result"]
    matched = trajectory(prior) == trajectory(out.report)
    bundle = out.save_verified(path / "bundle") if out.passed else None
    save(
        path / "record.json",
        dict(
            sha256=out.sha256,
            result=out.report,
            matched=matched,
            bundle=bundle,
            seconds=perf_counter() - t,
        ),
    )
    print(
        "Recovery trajectory matched",
        matched,
        "selected",
        out.selected_step,
        "qualified",
        out.passed,
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("model", "old", "previous", "root"):
        cli.add_argument(name, type=Path)
    revisit(**vars(cli.parse_args()))
