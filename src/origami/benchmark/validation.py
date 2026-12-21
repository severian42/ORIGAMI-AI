"""Recalculate results before rendering a local run. Aggregate replay has a narrower scope."""

import math
import numpy as np

from .convergence import read_json, digest
from .panel import MODELS, TASKS, PRIMARY, COUNTS, rows
from .readouts import CANDIDATES, SIMPLE, choose
from .trial import (
    calculate_report,
    replay_decisions,
    locked,
    verify_run,
    passes,
    select_rival,
)


def require_keys(obj, keys, field):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError("Missing or unexpected entries in " + field)


def votes(values, n, k, field, minimum=0):
    if (
        type(values) is not list
        or len(values) != n
        or any(type(x) is not int or not minimum <= x < k for x in values)
    ):
        raise ValueError("Invalid decisions in " + field)


def same(actual, expected, path):
    """Strict schemas, exact integers and booleans, tolerate float round-off."""
    if type(actual) is not type(expected):
        raise ValueError("Type mismatch in " + path)
    if isinstance(expected, dict):
        require_keys(actual, expected, path)
        for key, v in expected.items():
            same(actual[key], v, path + "." + key)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("Length mismatch in " + path)
        for i, v in enumerate(expected):
            same(actual[i], v, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not math.isfinite(actual) or not math.isclose(
            actual, expected, rel_tol=1e-11, abs_tol=1e-12
        ):
            raise ValueError("Value mismatch in " + path)
    elif actual != expected:
        raise ValueError("Value mismatch in " + path)


def check_selection(scores, conventional, simple):
    require_keys(scores, MODELS, "development models")
    for arm in MODELS:
        require_keys(scores[arm], TASKS, "development tasks")
        for row in scores[arm].values():
            dev = row["dev"]
            require_keys(dev, CANDIDATES, "development scores")
            votes(list(dev.values()), len(dev), row["n"] + 1, "dev counts")
            same(row["policy"], choose(dev, CANDIDATES), "selected policy")
            same(row["simple"], choose(dev, SIMPLE), "simple policy")
    for simple_only, actual in [(False, conventional), (True, simple)]:
        same(
            actual,
            {t: select_rival(scores, t, simple=simple_only) for t in TASKS},
            "rivals",
        )


def check_aggregate(data):
    """Check what follows from counts alone. Cannot reconstruct raw bootstrap draws."""
    from .science import SCIENCE_PINS

    check_selection(data["development"], data["conventional"], data["simple"])
    b = data["benchmark"]
    same(data["tasks"], list(TASKS), "tasks")
    same(data["primary"], list(PRIMARY), "primary")
    require_keys(b["scores"], TASKS, "scores")
    require_keys(b["paired"], TASKS, "pairs")
    means = {k: [] for k in ("joint", "frozen", "small", "raw", "conventional")}
    deltas = []
    for t in TASKS:
        n = COUNTS[t][1]
        s = b["scores"][t]
        require_keys(s, MODELS, "models")
        for a, m in s.items():
            require_keys(
                m,
                (*CANDIDATES, "selected", "inverse", "reverse", "shuffled"),
                "methods",
            )
            for row in m.values():
                same(row["total"], n, "total")
                votes([row["correct"]], 1, n + 1, "correct")
                same(row["accuracy"], row["correct"] / n, "accuracy")
            same(m["selected"], m[data["development"][a][t]["policy"]], "policy result")
        a, m = data["conventional"][t]
        pair = b["paired"][t]["conventional"]
        delta = s["joint"]["selected"]["correct"] - s[a][m]["correct"]
        same(pair["n"], n, "paired n")
        same(pair["fixes"] - pair["harms"], delta, "paired counts")
        same(pair["delta"], delta / n, "paired delta")
        if t in PRIMARY:
            deltas.append(delta / n)
            for k in ("joint", "frozen", "small"):
                means[k].append(s[k]["selected"]["accuracy"])
            means["raw"].append(s["frozen"]["first"]["accuracy"])
            means["conventional"].append(s[a][m]["accuracy"])
    same(
        data["mean_accuracy"], {k: float(np.mean(v)) for k, v in means.items()}, "means"
    )
    test = b["primary"]["conventional"]
    same(test["delta"], float(np.mean(deltas)), "primary delta")
    lo, hi = test["interval"]
    if not -1 <= lo <= hi <= 1:
        raise ValueError("Invalid confidence interval")
    same(b["passed"], passes(test, b["paired"]), "pass decision")
    science = data["science"]
    same(science["counts"], {t: n for t, (n, _) in SCIENCE_PINS.items()}, "ARC counts")
    require_keys(science["scores"], SCIENCE_PINS, "ARC tasks")
    for t, models in science["scores"].items():
        require_keys(models, MODELS, "ARC models")
        for m in models.values():
            require_keys(m, SCIENCE_METHODS, "ARC methods")
            votes(list(m.values()), len(m), science["counts"][t] + 1, "ARC results")
    return True


SCIENCE_METHODS = ("first", "mean", "native_A", "transferred", "shuffled", "blend")


def transfer_checks(root, out, info, main):
    """Separate a score-space fit from descriptive task controls. Never select on validation."""
    predictions = read_json(out / "transfer-predictions.json")
    require_keys(info, ("small", "frozen"), "transfer arms")
    require_keys(predictions, info, "transfer predictions")
    checks = {}
    for arm in info:
        checks[arm] = {}
        require_keys(info[arm], TASKS, "transfer tasks")
        require_keys(predictions[arm], TASKS, "transfer predictions")
        for t, method in info[arm].items():
            y = np.array([r["label"] for r in rows(root, t, True)])
            teacher = np.array(main["joint"][t]["mean"])
            pred = predictions[arm][t]
            require_keys(
                pred, ("native", "direct", "bridge", "mispaired"), "transfer methods"
            )
            counts = {}
            for k, v in pred.items():
                votes(v, len(y), 3 if t == "cb" else 2, "transfer")
                counts[k] = dict(
                    agree=int((teacher == v).sum()), correct=int((y == v).sum())
                )
            same(method["n"], len(y), "transfer n")
            same(method["teacher_correct"], int((teacher == y).sum()), "teacher")
            same(method["scores"], counts, "transfer scores")
            same(pred["native"], main[arm][t]["mean"], "source decisions")
            if method["accepted"]:
                if digest(out / "bridges" / f"{arm}-{t}.npz") != method["sha256"]:
                    raise ValueError("Transfer coefficients changed")
            else:
                same(pred["bridge"], pred["native"], "declined transfer")
            checks[arm][t] = transfer_diagnostic(y, pred, method)
    from .transfer import verify_maps

    verify_maps(out, info, predictions)
    return checks


def transfer_diagnostic(y, pred, method):
    # A fixed answer slot achieves at most the majority count on this panel.
    y = np.asarray(y)
    majority = int(np.bincount(y).max())
    correct = {k: int((y == v).sum()) for k, v in pred.items()}
    controls = max(majority, *(correct[k] for k in ("mispaired", "direct", "native")))
    return dict(
        best_fixed_slot=majority,
        best_control=controls,
        gain=correct["bridge"] - controls,
        collapse=bool(np.bincount(pred["bridge"]).max() >= 0.95 * len(y)),
        mispaired_pass=bool(method["mispaired_accepted"]),
        scope="descriptive only",
    )


def verify_results(inputs, output):
    """Replay a full panel from pinned inputs and local observations without loading an LLM."""
    from .science import prepare_science, science_metrics
    from .steer import steering_metrics, trace_hash

    root, out, config, manifest = verify_run(inputs, output)
    if config["smoke"] or not manifest["converged"]:
        raise ValueError("Full run required")
    plan = locked(out)
    costs, pred, edits = replay_decisions(out, config, plan)
    lock = digest(out / "decisions.json")
    same(
        read_json(out / "predictions.json"),
        dict(lock=lock, predictions=pred),
        "predictions",
    )
    report = read_json(out / "report.json")
    expected = calculate_report(root, out, config, plan, costs, pred, edits)
    expected["seconds"] = report["seconds"]
    same(report, expected, "report")
    prepare_science(root)
    science = {a: read_json(out / "science" / (a + ".json")) for a in MODELS}
    same(
        read_json(out / "science.json"), science_metrics(root, science, lock), "science"
    )
    transfer = read_json(out / "transfer.json")
    steering = read_json(out / "steering.json")
    trace = read_json(out / "steering-trace.json")
    for entry in (transfer, steering, trace):
        same(entry["lock"], lock, "run identity")
    if "trace_hash" in trace:
        same(trace["trace_hash"], trace_hash(trace["traces"]), "live trace identity")
        same(steering["seconds"], trace["seconds"], "steering time")
    same(steering["trace"], digest(out / "steering-trace.json"), "live trace")
    same(steering["tasks"], steering_metrics(root, config, trace["traces"]), "steering")
    same(
        transfer["predictions"],
        digest(out / "transfer-predictions.json"),
        "transfer digest",
    )
    return transfer_checks(root, out, transfer["methods"], pred)
