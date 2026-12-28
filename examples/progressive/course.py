"""Construct identical Evolve and explicitly supervised courses."""

import ast, json, re
from pathlib import Path
from origami import Model, Verify


def compare(skill, expected, actual):
    if not isinstance(actual, str) or not actual.strip() or len(actual) > 256:
        return False
    if skill == "python":
        # Only compare syntax. No model output gets executed.
        try:
            return ast.dump(ast.parse(expected, mode="eval")) == ast.dump(
                ast.parse(actual.strip(), mode="eval")
            )
        except (ValueError, SyntaxError, RecursionError):
            return False
    if skill == "svg":
        from origami.unified.visual import shape

        try:
            return shape(expected) == shape(actual)
        except ValueError:
            return False
    if skill in ("compose", "record"):
        if not Verify("json").accepts("", expected, actual):
            return False
        return type(next(iter(json.loads(actual).values()))) is type(
            next(iter(json.loads(expected).values()))
        )
    return Verify("number" if skill == "math" else "exact").accepts(
        "", expected, actual
    )


def rules(data):
    def check(skill):
        truth = {
            c["prompt"]: c["answer"]
            for r in data
            if r["skill"] == skill
            for c in r["cases"]
        }
        return Verify(
            "exact",
            lambda prompt, answer: compare(skill, truth[prompt], answer),
            "progressive-1",
        )

    return {k: check(k) for k in dict.fromkeys(r["skill"] for r in data)}


def bind(path, folder, mode, backend="mlx", *, pilot=False):
    study = json.loads((folder / "course.json").read_text())
    data = study["data"]
    if pilot:
        # Separate skill and labels, only used for backend smoke checks.
        data = [
            dict(
                skill="pilot",
                role=r["role"],
                group="pilot-" + r["group"],
                cases=[
                    dict(
                        prompt=f"Return red for day or blue for night.\nTime {i} is {word}.\nAnswer:",
                        answer=v,
                    )
                    for word, v in [("day", "red"), ("night", "blue")]
                ],
            )
            for i, r in enumerate(data[:26])
        ]
    if mode == "supervised":
        data = [
            dict(r, role="teach") if r["role"] in ("practice", "probe") else r
            for r in data
        ]
    runtime = Model.load(
        path, directory=folder / ("pilot" if pilot else mode), backend=backend
    )
    runtime.protect(**study["protected"])
    cfg = dict(
        weight_gb=10,
        context=1024,
        tokens=16,
        batch=6,
        depth=4,
        rank=8,
        steps=10 if not pilot else 2,
        seed=811,
        lr=0.00035,
        review_budget=0 if mode == "supervised" else 2,
        seconds=5400,
        max_updates=210,
        min_accuracy=0.75,
        min_pairs=0.6,
        max_lost=0,
    )
    job = runtime.course(
        data, verifier=rules(data), settings=cfg, rounds=3 if not pilot else 1
    )
    return runtime, job, ("both" if mode == "evolve" else "reset")
