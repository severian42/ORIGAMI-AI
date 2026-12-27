"""Measure forgetting if the latest native adapter must handle earlier requests alone."""

import json
from pathlib import Path
from time import perf_counter

from audit import external
from course import BASE, TASKS
from study import arguments, campaign


def compare(rows, earlier, latest):
    if (
        not rows
        or len(rows) % 12
        or len(earlier) != len(rows)
        or len(latest) != len(rows)
    ):
        raise ValueError("Supply matching nonempty families")

    def flags(outputs):
        return [
            isinstance(y, str) and y.strip() == r["answer"].strip()
            for y, r in zip(outputs, rows, strict=True)
        ]

    a, b = flags(earlier), flags(latest)

    def whole(v):
        return [all(v[j : j + 12]) for j in range(0, len(v), 12)]

    return dict(
        requests=len(rows),
        before=sum(a),
        after=sum(b),
        lost=sum(x and not y for x, y in zip(a, b)),
        fixed=sum(y and not x for x, y in zip(a, b)),
        families=len(rows) // 12,
        complete_before=sum(whole(a)),
        complete_after=sum(whole(b)),
        families_lost=sum(x and not y for x, y in zip(whole(a), whole(b))),
    )


def probe(runtime, job):
    start = perf_counter()
    runtime.verify(job)
    report = runtime.report()
    active = report["active"]
    live = [
        entry
        for entry in report["lessons"]
        if entry["revision"] == active.get(entry["skill"])
    ]
    last = next((r for r in reversed(live) if r["method"] == "native"), None)
    if not last:
        raise ValueError("No approved native route to test")
    tasks = {x[0]: x for x in [BASE, *TASKS]}
    tests = {x["name"]: x["test"] for x in job.spec["skills"]}
    out = {}
    with runtime.serve() as ask:
        for entry in live:
            skill = entry["skill"]
            if skill == last["skill"]:
                break
            panels = {}
            for name, rows in (
                ("qualification", tests[skill]),
                ("external", external(tasks[skill])),
            ):
                prompts = [r["prompt"] for r in rows]
                previous = ask(skill, prompts)
                latest = ask(last["skill"], prompts)
                if ask(skill, prompts) != previous:
                    raise ValueError("Failed to restore the prior route")
                panels[name] = dict(
                    previous=previous,
                    latest=latest,
                    counts=compare(rows, previous, latest),
                )
            out[skill] = panels
    return dict(
        latest=last["skill"],
        revision=last["revision"],
        probes=out,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    p = arguments()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run, job = campaign(a.model, a.run, a.backend, a.history, a.reverse)
    if run.report()["history"] != a.history:
        raise ValueError("Incorrect history")
    data = probe(run, job)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
