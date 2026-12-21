"""Aggregate-only local results. No prompts, file paths, activations or row IDs."""

from importlib.resources import files
from pathlib import Path
import json
import numpy as np

from .panel import PRIMARY, TASKS, ARMS
from .diagnostics import motion_report
from .convergence import read_json, digest


def summary(output, *, inputs=None):
    from .supplement import secondary

    out = Path(output)
    manifest = read_json(out / "trained.json")
    config = read_json(out / "panel.json")
    lock = read_json(out / "decisions.json")
    main = read_json(out / "report.json")
    extra = {
        key: read_json(out / f"{key}.json")
        for key in ("science", "steering", "transfer")
    }
    if (
        config["smoke"]
        or not manifest["converged"]
        or main["decisions"] != digest(out / "decisions.json")
        or any(report["lock"] != main["decisions"] for report in extra.values())
        or manifest["config"] != digest(out / "panel.json")
        or lock["trained"] != digest(out / "trained.json")
        or main["predictions"] != digest(out / "predictions.json")
        or extra["steering"]["trace"] != digest(out / "steering-trace.json")
        or extra["transfer"]["predictions"] != digest(out / "transfer-predictions.json")
    ):
        raise ValueError("Expected a complete matching set of reports")
    training = {}
    for arm in ARMS:
        p = out / arm / "work.json"
        if digest(p) != manifest["logs"][arm]:
            raise ValueError("Training history changed")
        training[arm] = read_json(p)
    avg = {}
    for key in ("joint", "frozen", "small", "conventional", "raw"):
        values = []
        for t in PRIMARY:
            arm, method = (
                lock["conventional"][t]
                if key == "conventional"
                else ("frozen", "first") if key == "raw" else (key, "selected")
            )
            values.append(main["scores"][t][arm][method]["accuracy"])
        avg[key] = float(np.mean(values))
    return dict(
        model="SmolLM2-360M",
        tasks=list(TASKS),
        primary=list(PRIMARY),
        versions=config["versions"],
        seed=config["seed"],
        backend=config["backend"],
        parameters=training["joint"]["parameters"],
        budget=config["budget"],
        mean_accuracy=avg,
        split={
            t: {k: len(v) if isinstance(v, list) else v for k, v in item.items()}
            for t, item in config["partition"].items()
        },
        training=training,
        train_seconds=manifest["seconds"],
        development=lock["scores"],
        conventional=lock["conventional"],
        simple=lock["simple"],
        compile_work=lock["costs"],
        benchmark=main,
        motion=motion_report(out),
        secondary=secondary(inputs, out) if inputs is not None else None,
        **extra,
    )


def dashboard(data, destination):
    """Render aggregate data as an offline page. Existing files are never overwritten."""

    def asset(name):
        return files("origami.workbench").joinpath(name).read_text(encoding="utf-8")

    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = (
        asset("panel.html")
        .replace("<!--ART-->", asset("brand.html"))
        .replace("PANEL_DATA", encoded)
    )
    path = Path(destination)
    with path.open("x", encoding="utf-8") as f:
        f.write(html)
    return path
