"""Post-hoc analysis only. Never feeds back into a forecast or the locked comparison."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
from score import ACTIONS, CAP, SEEDS, check_run, require
from origami.evolve.job import _key, _commit, _load, _open
from origami.evolve.episodes import predict, assess, encode


def explain(trial):
    # Only valid with two possible first tokens followed by one stop token.
    rows = [r for pair in trial["pairs"] for r in pair]
    conditional = mean(math.log1p(math.exp(-r["margin"])) for r in rows)
    total = 2 * mean(r["nll"] for r in rows)
    weaker = mean(min(x["margin"], y["margin"]) for x, y in trial["pairs"])
    return dict(
        sequence=total, code=conditional, format=total - conditional, weak=weaker
    )


def diagnose(model, path, data, seed):
    start = perf_counter()
    tasks = json.loads((data / f"lessons-{seed}.json").read_text())
    panel = json.loads((data / f"external-{seed}.json").read_text())
    setup, _, _, plans, arms = check_run(path, tasks, seed)
    scored = _load(path / "external.json")
    require(scored["panel"] == _key(panel), "Different panel")
    out = path / "diagnostic.json"
    require(not out.exists(), "Already diagnosed")
    observations = {}
    with _open(model, setup["backend"], setup["cfg"]) as net:
        require(
            net.profile == setup["model"] and setup["base"] == net.fold.identifier(),
            "Wrong checkpoint",
        )
        for name, plan in plans.items():
            s = tasks[name]
            labels = {tuple(y) for q, y, *_ in encode(net, s["teach"])}
            require(
                len(labels) == 2
                and all(len(y) == 2 for y in labels)
                and len({y[1] for y in labels}) == 1,
                "Need single-token codes and stop",
            )
            answers = dict(scored["results"][name]["scores"])
            extra = {}
            pilot = plan["pilot"]
            details = {}
            for k in ACTIONS:
                fit = arms[name][k]["checkpoints"]
                available = [
                    c for c in fit[:3] if pilot["seconds"] + c["seconds"] <= CAP
                ]
                tag = available[-1]["tag"] if available else "preserve"
                if tag not in answers:
                    require(
                        len(tag) == 64 and all(c in "0123456789abcdef" for c in tag),
                        "Invalid checkpoint",
                    )
                    require(
                        net.fold.load(path / (tag + ".safetensors"), audit_digest=tag)
                        == tag,
                        "Different adapter",
                    )
                    preds = predict(
                        net, s, [dict(prompt=r["prompt"]) for r in panel[name]], "full"
                    )
                    answers[tag] = extra[tag] = dict(
                        result=assess(s, panel[name], preds)
                    )
                details[k] = dict(
                    **explain(pilot["readings"][k]),
                    tag=tag,
                    paid=answers[tag]["result"]["both"],
                    free=answers[scored["results"][name]["choices"]["clock"][k]["tag"]][
                        "result"
                    ]["both"],
                    horizon=answers[fit[2]["tag"]]["result"]["both"],
                )
            require(
                details[pilot["action"]]["tag"]
                == scored["results"][name]["choices"]["clock"]["predictive"]["tag"],
                "Clock mismatch",
            )
            observations[name] = dict(actions=details, additional=extra)
        _commit(
            out,
            dict(
                observations=observations,
                seconds=perf_counter() - start,
                work=net.work,
                audit=_key(scored),
            ),
        )


def report(runs):
    rows = []
    seconds = 0
    extra = 0
    for seed in SEEDS:
        for name in ("qwen", "smol"):
            path = runs / f"{name}-{seed}"
            record = _load(path / "diagnostic.json")
            require(
                record["audit"] == _key(_load(path / "external.json")),
                "Wrong companion audit",
            )
            seconds += record["seconds"]
            for x in record["observations"].values():
                extra += len(x["additional"])
                rows.append(x["actions"])
    require(len(rows) == 48, "Incomplete audit")
    print("Extra scores", extra, "seconds", round(seconds, 2))
    for k in ACTIONS:
        print(
            k,
            {
                m: round(mean(r[k][m] for r in rows), 4)
                for m in ("sequence", "code", "format", "weak")
            },
        )
    # One action per target. Both hindsight maxima are unattainable in practice.
    picks = [min(ACTIONS, key=lambda k: r[k]["code"]) for r in rows]
    print("Conditional picks", dict(Counter(picks)))
    for metric in ("paid", "free", "horizon"):
        print(
            metric,
            "hindsight",
            sum(max(v[metric] for v in r.values()) for r in rows),
            "conditional",
            sum(r[k][metric] for r, k in zip(rows, picks)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--qwen")
    p.add_argument("--smol")
    a = p.parse_args()
    if a.qwen and a.smol:
        for seed in SEEDS:
            for name, model in (("qwen", a.qwen), ("smol", a.smol)):
                path = a.runs / f"{name}-{seed}"
                if not (path / "diagnostic.json").exists():
                    diagnose(model, path, a.data, seed)
    report(a.runs)
