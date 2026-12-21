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
    return limited_mlx(_steer)(root, out, conf, backend=conf["backend"])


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
    write(out / "steering-trace.json", dict(lock=lock, traces=traces))
    summary = {}
    for i, (t, samples) in enumerate(traces.items()):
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
    report = dict(
        tasks=summary,
        lock=lock,
        seconds=perf_counter() - start,
        trace=digest(out / "steering-trace.json"),
    )
    write(out / "steering.json", report)
    return report
