"""Supplemental absolute minimum. Freeze and reload all choices before scoring."""

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

from origami.unified.tracking import trajectory
from study import SEEDS, parent, fit, bind, digest, load, save, inputs
from audit_study import verify_one, verify_records, require, match, _manifest
from verify_changes import compare_panel


MODE = "global_validation_loss"


def choose(report):
    readings = trajectory(report)
    best = min(readings, key=lambda s: s["validation_loss"])
    require(len(readings) == 33 and best["nominated"], "minimum was nominated")
    return best["step"], best["selected"]


def run(model, old, root, backend):
    start = perf_counter()
    rows, _, obs = verify_records(old, root)
    cold = load(root / "cold.json")
    standard = inputs(root)
    path, pin = parent(old)
    meta = _manifest(path, pin)
    decisions = {}
    for seed in SEEDS:
        key = f"{seed}-validation_loss"
        control = rows[key]
        step, reuse = choose(control["result"])
        if reuse:
            row = control
            if row["bundle"]:
                require(
                    cold["verified"][key]["answers"] == row["result"]["observation"],
                    "previous replay",
                )
        else:
            key = f"{seed}-{MODE}"
            fit(model, old, root, MODE, seed, backend)
            row = verify_one(root, key, standard, meta, pin, MODE, seed)
            match([row, control])
            require(choose(row["result"]) == (step, True), "changed minimum")
            if row["bundle"]:
                m, job, _ = bind(model, root, "evolve", backend)
                m.open_run(job).verify()
                with m.open_shared(root / key / "bundle", sha256=row["bundle"]) as ask:
                    outputs = {k: ask(v) for k, v in obs.items()}
                require(outputs == row["result"]["observation"], "minimum replay")
                save(root / key / "cold.json", outputs)
        decisions[str(seed)] = dict(
            key=key, step=step, reused=reuse, record=digest(root / key / "record.json")
        )
        print(seed, step, key, flush=True)
    save(root / "minimum.json", dict(choices=decisions, seconds=perf_counter() - start))


def score(old, root):
    rows, _, _ = verify_records(old, root)
    standard = inputs(root)
    summary = load(root / "summary.json")
    cold = load(root / "cold.json")
    choices = load(root / "minimum.json")["choices"]
    path, pin = parent(old)
    meta = _manifest(path, pin)
    require(
        digest(root / "outside.json") == load(root / "inputs.lock")["outside.json"],
        "key",
    )
    targets = load(root / "outside.json")
    require(
        standard["observe"]
        == {k: [r["prompt"] for r in v] for k, v in targets.items()},
        "order",
    )
    result = {}
    delta = []
    kept = []
    for seed in SEEDS:
        opt = choices[str(seed)]
        key = opt["key"]
        ref = rows[f"{seed}-validation_loss"]
        step, reuse = choose(ref["result"])
        require(step == opt["step"] and opt["reused"] == reuse, "frozen decision")
        mode = "validation_loss" if reuse else MODE
        require(
            key == f"{seed}-{mode}"
            and digest(root / key / "record.json") == opt["record"],
            "sealed record",
        )
        row = verify_one(root, key, standard, meta, pin, mode, seed)
        match([ref, row])
        report = row["result"]
        require(choose(report) == (step, True), "minimum")
        previous = cold["verified"]["parent"]["answers"]
        require(previous == report["reference"], "starting answers")
        if row["bundle"]:
            answers = (
                cold["verified"][key]["answers"]
                if reuse
                else load(root / key / "cold.json")
            )
            require(answers == report["observation"], "reloaded answers")
        else:
            answers = previous
        counts = compare_panel(
            targets, previous, answers, set(report["previous_skills"])
        )["counts"]
        selected = summary["arms"][f"{seed}-receiver"]["retained"]
        delta.append(selected["families"] - counts["complete"])
        kept.append(selected)
        result[str(seed)] = dict(
            step=step,
            reused=reuse,
            passed=report["passed"],
            families=counts["complete"],
            old_lost=counts.get("old_lost", 0),
            seconds=row["seconds"],
        )
    win = bool(
        mean(delta) >= 1
        and sum(x > 0 for x in delta) >= 2
        and all(not r["old_lost"] for r in kept)
        and sum(r["reminder"] > summary["parent"]["reminder"] for r in kept) >= 2
    )
    return dict(orders=result, delta=delta, win=win)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    args = p.parse_args()
    if args.model:
        run(args.model, args.old, args.root, args.backend)
    else:
        import json

        print(json.dumps(score(args.old, args.root), indent=2))
