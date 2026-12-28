"""Exploratory follow-up. One fixed final native adapter per arm, one call across all prompts."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from course import bind, compare
from evaluate import ARMS, load, save
from score import count


def fixed(path, root, mode, backend):
    model, job, _ = bind(path, root, mode, backend)
    run = model.open_run(job)
    active = model.memory.active
    if active != load(root / (mode + ".json"))["active"]:
        raise ValueError("The active selection changed")
    latest = [
        i["skill"]
        for i in run.report()["lessons"]
        if i["method"] == "native" and active.get(i["skill"]) == i["revision"]
    ][-1]
    if latest != "svg":
        raise ValueError(
            "This follow-up requires the last retained native skill to be SVG"
        )
    ext = load(root / "outside.json")
    history = load(root / (mode + "-outside.json"))["rows"]
    data = [(r["skill"], c) for r in ext for c in r["cases"]]
    if len(data) != 168:
        raise ValueError("Expected 168 independent prompts")
    start = perf_counter()
    with model.serve(required=[latest]) as ask:
        out = ask(latest, [c["prompt"] for _, c in data])
    costs = perf_counter() - start
    counts = {}
    outputs = {}
    for skill in history:
        group = [
            (case, y) for (k, case), y in zip(data, out, strict=True) if k == skill
        ]
        values = [compare(skill, c["answer"], y) for c, y in group]
        original = [
            compare(skill, c["answer"], y)
            for (c, _), y in zip(group, history[skill]["route"], strict=True)
        ]
        outputs[skill] = [y for _, y in group]
        if skill == latest and outputs[skill] != history[skill]["route"]:
            raise RuntimeError("Different behavior on the same receiver")
        counts[skill] = dict(
            **count(values),
            reworded=count(values[12:])["pairs"],
            lost_vs_route=sum(
                a and not b for a, b in zip(original, values, strict=True)
            ),
        )
    return dict(counts=counts, outputs=outputs, revision=active[latest], seconds=costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    args = parser.parse_args()
    for name, digest in load(args.study / "inputs.json").items():
        if hashlib.sha256((args.study / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed inputs")
    for mode in ARMS:
        dest = args.study / (mode + "-fixed.json")
        if not dest.exists():
            record = fixed(args.model, args.study, mode, args.backend)
            save(dest, record)
        print(mode, json.dumps(load(dest)["counts"]), flush=True)
