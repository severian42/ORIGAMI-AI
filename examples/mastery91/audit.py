"""Cold-start, single-request external panel. No training or checked retries."""

from pathlib import Path
from time import perf_counter
import json
from course import BASE, TASKS
from study import arguments, campaign
from origami import RelationalMasteryGate


def external(task):
    name, *words = task
    rows = []
    # Each setting has two new phrasings per known vocabulary and two
    # groups containing the fourth phrase pair, absent from all course roles.
    for k in range(8):
        aidx = k % 4
        for view in range(6):
            for bit in (0, 1):
                a, b = words[aidx][bit], words[aidx][1 - bit]
                # Every view uses a separately issued instruction.
                alias = words[(aidx + 1) % 3][bit]
                left, right = ("Current", "Old") if view == 4 else ("Old", "Current")
                if k < 4:
                    prompt = [
                        f"The owner chose {a}.",
                        f"Latest decision: {alias}.",
                        f"Region: south. The owner chose {a}.",
                        f"Current: {a}. Old: {a}.",
                        f"{left}: {a}. {right}: {b}.",
                        f"{left}: {a}. {right}: {b}.",
                    ][view]
                else:
                    prompt = [
                        f"For this user, {a}.",
                        f"The requested setting is {alias}.",
                        f"For this user, {a}. Theme: coral.",
                        f"Previous request: {a}. Now: {a}.",
                        f"{left} request: {a}. {right} request: {b}.",
                        f"{left} request: {a}. {right} request: {b}.",
                    ][view]
                rows.append(
                    dict(
                        group=f"{name}-audit-{k}-{view}",
                        prompt=f"{name} / X{k}. {prompt}\nEnabled:",
                        answer=("yes", "no")[bit ^ (view == 5)],
                    )
                )
    return rows


def trial(runtime, job):
    start = perf_counter()
    report = runtime.report()
    replay = runtime.recheck(job)
    if set(replay) != set(report["active"]):
        raise ValueError("Incomplete qualification replay")
    watch = [f"Item: 23\nCopy: 23\nItem: {i}\nCopy:" for i in range(80, 96)]
    results = {}
    with runtime.serve() as ask:
        base = ask(None, watch)
        for task in [BASE, *TASKS]:
            key = task[0]
            rows = external(task)
            inputs = [r["prompt"] for r in rows]
            active = key in replay
            outputs = ask(key, inputs) if active else [None] * len(inputs)
            stress = ask(key, watch) if active else []
            results[key] = dict(
                outputs=outputs,
                stress=stress,
                score=RelationalMasteryGate().evaluate(rows, outputs),
            )
        for key in reversed(replay):
            task = next(x for x in [BASE, *TASKS] if x[0] == key)
            prompts = [r["prompt"] for r in external(task)]
            if ask(key, prompts) != results[key]["outputs"]:
                raise RuntimeError("Switching changed a skill")
        final = ask(None, watch)
        if base != final:
            raise RuntimeError("Bypass regression")
    return dict(
        seconds=perf_counter() - start,
        base=base,
        final=final,
        replay=replay,
        results=results,
    )


if __name__ == "__main__":
    p = arguments()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run, job = campaign(a.model, a.run, a.backend, a.history, a.reverse)
    if run.report()["history"] != a.history:
        raise ValueError("Incorrect history mode")
    payload = json.dumps(trial(run, job), indent=2, allow_nan=False)
    with a.output.open("x") as f:
        f.write(payload)
