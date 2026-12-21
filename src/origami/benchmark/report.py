"""Aggregate-only local results. No prompts, file paths, activations or row IDs."""

from importlib.resources import files
from pathlib import Path
import json
from hashlib import sha256
import numpy as np

from .panel import PRIMARY, TASKS, ARMS
from .diagnostics import motion_report
from .convergence import read_json, digest
from .validation import verify_results, check_aggregate


def fingerprint(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


PANEL40 = "e38ed62f230a086539a08d42e83615eb8820c8bc3ac4f88a5ed87fc87669c7cf"


def verify_archive(data):
    """Offline aggregate replay. Verify exact bundled content and aggregate arithmetic."""
    check_aggregate(data)
    if fingerprint(data) != PANEL40:
        raise ValueError("This aggregate differs from the published panel-40 record")
    return True


def summary(output, *, inputs=None):
    from .supplement import secondary

    if inputs is None:
        raise ValueError(
            "Supply inputs= for local verification. Use verify_archive for the bundled aggregate."
        )
    controls = verify_results(inputs, output)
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
    data = dict(
        transfer_controls=controls,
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
        secondary=secondary(inputs, out),
        **extra,
    )

    check_aggregate(data)
    data["replay_digest"] = fingerprint(data)
    return data


def dashboard(data, destination, *, resume=False):
    """Render aggregate data as an offline page. Existing files are never overwritten."""

    def asset(name):
        return files("origami.workbench").joinpath(name).read_text(encoding="utf-8")

    scope = "Aggregate replay · no per-question verification"
    if "benchmark" in data:
        if "replay_digest" in data:
            check_aggregate(data)
            if data["replay_digest"] != fingerprint(
                {k: v for k, v in data.items() if k != "replay_digest"}
            ):
                raise ValueError("Report changed since replay. Run summary again.")
            scope = "Local replay · scores checked against saved decisions"
        else:
            verify_archive(data)
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = (
        asset("panel.html")
        .replace("<!--ART-->", asset("brand.html"))
        .replace("PANEL_SCOPE", scope)
        .replace("PANEL_DATA", encoded)
    )
    path = Path(destination)
    if resume and path.exists():
        if path.read_text(encoding="utf8") != html:
            raise ValueError(
                "Stale dashboard. Archive the previous HTML and resume again."
            )
        return path
    import tempfile, os

    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            f.write(html)
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return path
