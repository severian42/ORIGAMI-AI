"""Paired live residual edits with nuisance projection and shuffled-coordinate controls."""

from time import perf_counter

import numpy as np

from .convergence import TASKS, digest, write, limited_mlx
from .panel import rows
from .data import task_parts
from .trial import verify_run, location, locked, cluster_ids, effects


def steer_panel(inputs, output):
    """Run the public autonomous controller, separately from final-state arithmetic."""
    root, out, conf, manifest = verify_run(inputs, output)
    locked(out)
    if not manifest["converged"] or conf["smoke"]:
        raise ValueError("Full run required")
    if (out / "steering.json").exists():
        raise FileExistsError("Steering already scored")
    trace = out / "steering-trace.json"
    if trace.exists():
        from .convergence import read_json

        saved = read_json(trace)
        if saved["lock"] != digest(out / "decisions.json"):
            raise ValueError("Stale steering trace")
        if saved.get("trace_hash") != trace_hash(saved["traces"]):
            raise ValueError(
                "Unverified steering trace. Preserve this run and inspect the saved trace."
            )
        if "seconds" not in saved:
            raise ValueError(
                "Legacy steering trace lacks timing. Preserve it and rerun in a fresh directory."
            )
        return finish_steering(root, out, conf, saved)
    return limited_mlx(_steer)(root, out, conf, backend=conf["backend"])


def trace_hash(traces):
    from hashlib import sha256
    import json

    return sha256(
        json.dumps(traces, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _steer(root, out, conf, *, backend):
    from origami import autonomous

    folder = location(root, out, "joint")
    backend = "mlx" if backend == "mlx" else "hf"
    lock = digest(out / "decisions.json")
    traces = {}
    start = perf_counter()
    with autonomous(str(folder), backend=backend, device=conf["device"]) as bot:
        for t in TASKS:
            print("Steer", t, flush=True)
            samples = []
            for r in rows(root, t, True, blind=True)[:24]:
                q, options = task_parts(t, r)
                answer = bot.reflect(q, options, compare=True)
                summary = answer.inspect()
                tr = answer.trace
                if not tr["restored"]:
                    raise ArithmeticError("Intervention leaked across calls")
                base = np.array(tr["scores"][0])
                p = {
                    key: options.index(summary[key]) if summary[key] in options else -1
                    for key in (
                        "first_read",
                        "balanced",
                        "calibrated",
                        "native",
                        "proposal",
                        "answer",
                    )
                }
                for control in ("shuffled", "unfiltered"):
                    p[control] = int(np.argmax(base + tr[control]["effect"]))
                    p[control + "_proposal"] = int(tr[control]["winner"])
                samples.append(
                    dict(
                        idx=r["idx"],
                        predictions=p,
                        layer=tr["layer"],
                        strength=tr["strength"],
                        edited=tr["edited"],
                        restored=tr["restored"],
                        order_sensitive=summary["order_sensitive"],
                        drift=tr["drift"],
                        retained=tr["retained"],
                        base=base.tolist(),
                        effect=tr["effect"],
                        shuffled=tr["shuffled"]["effect"],
                        unfiltered=tr["unfiltered"]["effect"],
                        work=answer.work,
                        primary=tr["primary_work"],
                    )
                )
            traces[t] = samples
    saved = dict(
        lock=lock,
        traces=traces,
        trace_hash=trace_hash(traces),
        seconds=perf_counter() - start,
    )
    write(out / "steering-trace.json", saved)
    return finish_steering(root, out, conf, saved)


def finish_steering(root, out, conf, saved):
    report = dict(
        tasks=steering_metrics(root, conf, saved["traces"]),
        lock=saved["lock"],
        seconds=saved["seconds"],
        trace=digest(out / "steering-trace.json"),
    )
    write(out / "steering.json", report)
    return report


def steering_metrics(root, conf, traces):
    from .validation import require_keys, votes

    require_keys(traces, TASKS, "steering tasks")
    summary = {}
    for i, t in enumerate(TASKS):
        samples = traces[t]
        names = (
            "first_read",
            "balanced",
            "calibrated",
            "native",
            "proposal",
            "answer",
            "shuffled",
            "unfiltered",
            "shuffled_proposal",
            "unfiltered_proposal",
        )
        for sample in samples:
            require_keys(sample["predictions"], names, "steering methods")
            if sample["restored"] is not True:
                raise ValueError("Live intervention was not restored")
            votes(
                list(sample["predictions"].values()),
                len(names),
                3 if t == "cb" else 2,
                "steering",
                minimum=-1,
            )
        records = rows(root, t, True)[:24]
        gold = np.array([r["label"] for r in records])
        if [r["idx"] for r in records] != [r["idx"] for r in samples]:
            raise ValueError("Mismatched live rows")
        groups = cluster_ids(t, records)
        pred = {
            k: np.array([r["predictions"][k] for r in samples])
            for k in samples[0]["predictions"]
        }
        comparisons = {}
        for a, b in (
            ("native", "first_read"),
            ("answer", "balanced"),
            ("native", "unfiltered"),
            ("native", "shuffled"),
            ("proposal", "calibrated"),
            ("answer", "proposal"),
        ):
            comparisons[a + "_vs_" + b] = effects(
                gold, pred[a], pred[b], groups, conf["seed"] + 52 + i
            )[0]
        summary[t] = dict(
            correct={k: int((gold == v).sum()) for k, v in pred.items()},
            n=len(gold),
            flips=int((pred["native"] != pred["first_read"]).sum()),
            paired=comparisons,
            sensitive=sum(r["order_sensitive"] for r in samples),
            edits=sum(r["edited"] for r in samples),
            restores=sum(r["restored"] for r in samples),
            final_drift=float(np.mean([r["drift"][-1] for r in samples])),
            work={
                k: sum(r["work"][k] for r in samples)
                for k in ("prefills", "prompt_tokens", "edits")
            },
            primary_reads=sum(r["primary"]["prefills"] for r in samples),
        )
    return summary
