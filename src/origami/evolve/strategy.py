"""Supervised recipe trials and an independent final audit of one retained branch."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .adaptive import BASE, RULES, StrategyEvidence, select_strategy
from .artifacts import write_once
from .evidence import digest_report
from .invariant import OBJECTIVES

SCHEMA = "origami.adaptive/1"


def observe_development(engine, validation, development):
    """Collect stopped answers on development only. Logits are a separate measurement."""
    from .predictive import transfer_rows, _margins

    primary = "primary"
    if not development or primary in development:
        raise ValueError("Supply alternate development layouts and reserve 'primary'")
    first = engine._sets(validation, set(), panel="validation")
    extra = transfer_rows(engine, development, set())
    panels = {primary: first["target"], **extra}
    ref = [(r[3], r[2]) for r in first["target"]]
    if (
        len(ref) < 4
        or len(ref) % 2
        or len({k for k, y in ref}) != len(ref) // 2
        or any(
            k != v or k is None or {a, b} != {"A", "B"}
            for (k, a), (v, b) in zip(ref[::2], ref[1::2])
        )
        or any([(r[3], r[2]) for r in rows] != ref for rows in extra.values())
    ):
        raise ValueError("Use at least two aligned validation pairs per view")

    def capture():
        out = engine._measure(first)
        other = engine._measure(extra)
        guards = [
            x == r[2]
            for k, rows in first.items()
            if k != "target"
            for r, x in zip(rows, out[k], strict=True)
        ]
        hits = []
        signed = []
        for k, rows in panels.items():
            predicted = out["target"] if k == primary else other[k]
            if engine.config.preserve_format:
                guards.extend(p in ("A", "B") for p in predicted)
            hits.append(
                np.array(
                    [p == r[2] for p, r in zip(predicted, rows, strict=True)]
                ).reshape(-1, 2)
            )
            signed.append(_margins(engine, rows)[0])
        return dict(
            hits=np.stack(hits, 1).tolist(),
            margins=np.stack(signed, 1).tolist(),
            protected=guards,
        )

    with engine._original():
        before = capture()
    after = capture()
    return dict(
        views=list(panels),
        before=before,
        after=after,
        identifier=engine.fold.identifier(),
    )


def _read(path):
    if path.stat().st_size > 32000000:
        raise ValueError("Oversized trial")
    return json.loads(path.read_bytes())


def _write(path, data):
    write_once(path, json.dumps(data, allow_nan=False, indent=2).encode())


def _trialset(objectives, rates):
    if (
        not isinstance(objectives, (list, tuple))
        or not objectives
        or any(m not in OBJECTIVES[1:] for m in objectives)
        or len(set(objectives)) != len(objectives)
        or not isinstance(rates, (tuple, list))
        or not rates
        or any(type(r) not in (float, int) or not 1e-7 <= r <= 0.01 for r in rates)
        or len(set(rates)) != len(rates)
        or len(rates) * len(objectives) > 16
    ):
        raise ValueError("Use distinct objectives and learning rates, up to 16 trials")
    return {
        f"{m}-{i}": dict(format_objective=m, lr=r)
        for m in objectives
        for i, r in enumerate(rates)
    }


def _choose(task, root, plan):
    if (
        plan["schema"] != SCHEMA
        or task._fingerprint() != plan["task"]
        or plan["settings"].get("preserve_format") is not True
    ):
        raise ValueError("Different task")
    candidates = {}
    branch = {}
    reference = None
    identity = None
    updates = 0
    for name, settings in _trialset(plan["objectives"], plan["rates"]).items():
        d = root / name
        trial = _read(d / "decision.json")
        if (
            trial["status"] != "developed"
            or trial["task_sha256"] != plan["task"]
            or trial["adaptive_settings"] != {**plan["settings"], **settings}
            or (d / "skill.safetensors").exists()
            or (d / "report.json").exists()
        ):
            raise ValueError("Development trial mismatch")
        evidence = trial["strategy"]
        digest = digest_report([evidence["before"], evidence["views"]])
        if reference is None:
            identity = trial["identity"]
            reference = digest
        if reference != digest or identity != trial["identity"]:
            raise ValueError("Inconsistent frozen reference or checkpoint")

        def pack(item):
            return StrategyEvidence(
                tuple(map(str, range(len(item["hits"])))), evidence["views"], **item
            )

        base = pack(evidence["before"])
        candidates[name] = pack(evidence["after"])
        updates += trial["work"]["updates"]
        branch[name] = dict(
            identifier=evidence["identifier"], digest=digest_report(trial)
        )
    selected = select_strategy(base, candidates, rule=plan["rule"])
    return dict(
        **selected,
        plan=digest_report(plan),
        identity=identity,
        branches=branch,
        search_updates=updates,
    )


def adapt(
    task,
    model,
    out,
    *,
    objectives,
    rates,
    settings,
    backend,
    device,
    max_weight_gb,
    rule,
    progress,
):
    if (
        not task._development
        or task._lesson["settings"].get("format_objective", "off") == "off"
    ):
        raise ValueError(
            "Build a task with RSI.invariant and distinct validation layouts"
        )
    if rule not in RULES:
        raise ValueError("Unknown selection rule")
    opts = dict(settings or {})
    if opts.get("preserve_format", True) is not True:
        raise ValueError("Adaptation requires valid answer preservation")
    opts["preserve_format"] = True
    if "format_objective" in opts or "lr" in opts:
        raise ValueError("Use objectives and rates instead")
    if rates is None:
        rates = [task._lesson["settings"]["lr"]]
    recipes = _trialset(objectives, rates)
    t = perf_counter()
    root = Path(out)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan = dict(
        schema=SCHEMA,
        task=task._fingerprint(),
        objectives=list(objectives),
        rates=list(rates),
        rule=rule,
        settings=opts,
    )
    _write(root / "plan.json", plan)
    run = dict(
        backend=backend, device=device, max_weight_gb=max_weight_gb, progress=progress
    )
    model_id = None
    for name, delta in recipes.items():
        trial = task.run(
            model,
            out=root / name,
            settings={**opts, **delta},
            development_only=True,
            expected_model=model_id,
            **run,
        )
        model_id = trial["identity"]["model"]
    selection = _choose(task, root, plan)
    _write(root / "selection.json", selection)
    choice = selection["choice"]
    status = "preserved"
    work = selection["search_updates"]
    if choice != BASE:
        result = task.run(
            model,
            out=root / "final",
            settings={**opts, **recipes[choice]},
            records=True,
            expected_model=model_id,
            expected_adapter=selection["branches"][choice]["identifier"],
            **run,
        )
        work += result["work"]["updates"]
        status = result["status"]
    summary = dict(
        schema=SCHEMA,
        choice=choice,
        status=status,
        accepted=status == "accepted",
        updates=work,
        selection=digest_report(selection),
        seconds=perf_counter() - t,
    )
    _write(root / "result.json", summary)
    return dict(**summary, comparison=selection)


def verify_adaptation(task, directory):
    root = Path(directory)
    plan = _read(root / "plan.json")
    selected = _choose(task, root, plan)
    result = _read(root / "result.json")
    if _read(root / "selection.json") != selected or result[
        "selection"
    ] != digest_report(selected):
        raise ValueError("Changed selection")
    status = "preserved"
    total = selected["search_updates"]
    choice = selected["choice"]
    final = root / "final"
    if choice == BASE:
        if final.exists():
            raise ValueError("Unexpected final branch")
    else:
        status = task.verify_run(final)["status"]
        d = _read(final / "decision.json")
        report = _read(final / "report.json")
        expected = _trialset(plan["objectives"], plan["rates"])[choice]
        if (
            d["identity"] != selected["identity"]
            or report["rounds"][-1]["identifier"]
            != selected["branches"][choice]["identifier"]
            or any(
                report["settings"][k] != v
                for k, v in {**plan["settings"], **expected}.items()
            )
        ):
            raise ValueError("Final run differs from selected trial")
        total += d["work"]["updates"]
    if (
        result["schema"] != SCHEMA
        or result["status"] != status
        or result["choice"] != choice
        or result["accepted"] is not (status == "accepted")
        or result["updates"] != total
    ):
        raise ValueError("Invalid result")
    return dict(choice=choice, status=status, updates=total, trials=selected["trials"])
