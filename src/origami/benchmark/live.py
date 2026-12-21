"""Supplementary live controller test. Never used to choose the primary policy."""

from pathlib import Path
from time import perf_counter
import numpy as np

from .data import digest, load, prepare, task_parts
from .evaluate import get, metrics, paired
from .train import write


def replay(inputs, output):
    """Run the public, frozen-weight controller on every validation question."""
    from .engines import limited_mlx

    backend = get(Path(output) / "config.json")["backend"]
    return limited_mlx(_replay)(inputs, output, backend=backend)


def _replay(inputs, output, *, backend):
    from origami import autonomous

    folder = Path(output)
    start = perf_counter()
    config = get(folder / "config.json")
    report = get(folder / "report.json")
    if (
        config["smoke"]
        or report["split"] != "validation"
        or (folder / "live.json").exists()
        or digest(folder / "config.json") != report["selection"]["config_sha256"]
        or digest(folder / "origami/model.safetensors")
        != report["costs"]["origami"]["training"]["weights_sha256"]
    ):
        raise ValueError(
            "A completed, unchanged full run and fresh live output are required"
        )
    task = config["task"]
    rows = load(prepare(inputs), task, True)
    backend = "mlx" if backend == "mlx" else "hf"
    stages = (
        "first_read",
        "balanced",
        "calibrated",
        "edited_native",
        "proposal",
        "answer",
    )
    predictions = {key: [] for key in stages}
    interventions = []
    with autonomous(
        str(folder / "origami"), backend=backend, device=config["device"]
    ) as bot:
        profile = {
            k: bot.session.info[k] for k in ("backend", "device", "dtype", "layers")
        }
        for r in rows:
            q, options = task_parts(task, r)
            result = bot.reflect(q, options)
            s = result.inspect()
            applied = s["edited_native"] is not None
            if applied and not result.trace["restored"]:
                raise ArithmeticError("An intervention did not restore clean scores")
            for stage in stages:
                answer = s[stage]
                if stage == "edited_native" and not applied:
                    answer = s["first_read"]
                predictions[stage].append(
                    options.index(answer) if answer in options else -1
                )
            interventions.append(
                dict(
                    idx=r["idx"],
                    edited=applied,
                    layer=result.trace.get("layer"),
                    restored=result.trace.get("restored"),
                    action=s["action"],
                    reads=s["work"]["prefills"],
                )
            )
    gold = np.array([r["label"] for r in rows])
    scores = {
        key: metrics(gold, np.array(p), len(options)) for key, p in predictions.items()
    }
    diffs = {
        key: paired(gold, np.array(predictions["answer"]), np.array(predictions[key]))
        for key in ("first_read", "balanced", "calibrated")
    }
    result = dict(
        scores=scores,
        comparisons=diffs,
        profile=profile,
        edits=sum(x["edited"] for x in interventions),
        reads=sum(x["reads"] for x in interventions),
        seconds=perf_counter() - start,
    )
    write(
        folder / "live.json",
        dict(summary=result, interventions=interventions, predictions=predictions),
    )
    return result
