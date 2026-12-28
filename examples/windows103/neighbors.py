"""Post-selection diagnostic in a dedicated process. Never exports a model."""

from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import argparse

from origami.unified import shared
from study import ALL, inputs, load, parent, bind, compare, save, digest

STEPS = (12, *range(16, 23), 24, 36)


class Complete(Exception):
    """End the diagnostic before it can reach audit or candidate export."""


def inspect(model, old, root):
    start = perf_counter()
    data = inputs(root)
    file = root / "1032-adaptive" / "record.json"
    source = load(file)["result"]
    if not source["passed"] or source["windows"]["mode"] != "adaptive":
        raise ValueError("Expected the original approved run")
    states = []
    for epoch in source["trace"]["rounds"]:
        w = epoch["window"]
        states.extend(w["identifiers"] + [w["endpoint"]])
    if len(states) != 36 or states[18] != source["chosen"]:
        raise ValueError("Unexpected original trajectory")
    panel = {k: [dict(prompt=q) for q in v] for k, v in data["observe"].items()}
    m, job, _ = bind(model, root, "evolve", "mlx")
    learner = m.open_run(job)
    advance = shared.update
    answers = {}
    ids = []

    def clock():
        if perf_counter() - start > 900:
            raise TimeoutError("Diagnostic budget exhausted")

    def observe(net, *args, **kwargs):
        trace = advance(net, *args, **kwargs)
        ids.append(net.fold.identifier())
        n = len(ids)
        if ids[-1] != states[n - 1]:
            raise ValueError(f"Different adapter at step {n}")
        if n in STEPS:
            answers[str(n)] = shared._ask(net, panel, clock)
            if net.fold.identifier() != ids[-1]:
                raise ValueError("Observation changed model")
            print("Read step", n, flush=True)
        if n == 36:
            raise Complete
        return trace

    # Instrument this process only, without changing the production API.
    with patch.object(shared, "update", observe):
        try:
            learner.consolidate(
                **data,
                parent=parent(old),
                checkers={k: partial(compare, k) for k in ALL},
                version="course-1",
                replay_pairs=4,
                epochs=3,
                seed=1032,
                lr=0.0003,
                max_updates=36,
                seconds=900,
            )
        except Complete:
            pass
        else:
            raise RuntimeError("Expected to stop before any audit")
    if states != ids or answers["19"] != source["observation"]:
        raise ValueError("Failed to reproduce the approved answers")
    save(
        root / "neighbors.json",
        dict(
            source=digest(file),
            ids=ids,
            answers=answers,
            seconds=perf_counter() - start,
        ),
    )


def report(root):
    data = load(root / "neighbors.json")
    record = root / "1032-adaptive" / "record.json"
    if (
        data["source"] != digest(record)
        or digest(root / "outside.json") != load(root / "inputs.lock")["outside.json"]
    ):
        raise ValueError("Inputs changed")
    source = load(record)["result"]
    truth = load(root / "outside.json")

    def marks(out, k):
        return [
            compare(k, r["answer"], y) for r, y in zip(truth[k], out[k], strict=True)
        ]

    def groups(a):
        return sum(all(a[i : i + 4]) for i in range(0, len(a), 4))

    base = {k: marks(source["reference"], k) for k in ALL}
    print(
        "Step | Answers | Families | Old losses | Reminder answers | Reminder families"
    )
    for n in STEPS:
        out = data["answers"][str(n)]
        hits = {k: marks(out, k) for k in ALL}
        lost = sum(
            a and not b
            for k in ALL
            if k != "reminder"
            for a, b in zip(base[k], hits[k], strict=True)
        )
        print(
            n,
            sum(sum(v) for v in hits.values()),
            sum(groups(v) for v in hits.values()),
            lost,
            sum(hits["reminder"]),
            groups(hits["reminder"]),
            sep=" | ",
        )
    print("Diagnostic seconds", round(data["seconds"], 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(dest="action", required=True)
    run = cmd.add_parser("run")
    for arg in ("model", "old", "root"):
        run.add_argument(arg, type=Path)
    cmd.add_parser("report").add_argument("root", type=Path)
    args = vars(p.parse_args())
    (inspect if args.pop("action") == "run" else report)(**args)
