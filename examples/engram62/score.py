"""External evaluation. Refuse to run until all four training ledgers are complete."""

import argparse, json, itertools
from collections import Counter
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import mlx.core as mx
from origami import DynamicEngram
from origami.evolve.job import _load, _commit, _key
from origami.evolve.engram_memory import Memory, authorize, rank
from study import (
    METHODS,
    SEEDS,
    RATES,
    CAP,
    Native,
    checker,
    digest,
    flatten,
    fit_control,
    control_output,
    schedule,
)


def require(x, msg):
    if not x:
        raise ValueError(msg)


def validate(runs, data):
    pool = json.loads((data / "lessons.json").read_text())
    for seed in SEEDS:
        for m in ("qwen", "smol"):
            path = runs / f"{m}-{seed}"
            meta = _load(path / "plan.json")
            ledger = _load(path / "done.json")
            require(
                meta["seed"] == seed
                and meta["inputs"] == _key(pool)
                and meta["schedule"] == schedule(seed)
                and meta["cap"] == CAP
                and _key(meta["rates"]) == _key(RATES),
                "Bad input binding",
            )
            require(len(ledger["files"]) == 16, "Missing stage")
            for b, order in enumerate(schedule(seed)):
                versions = dict.fromkeys(METHODS)
                for j, name in enumerate(order):
                    folder = path / str(b)
                    stage = folder / f"stage-{j}.json"
                    require(
                        digest(stage) == ledger["files"][str(stage.relative_to(path))],
                        "Changed record",
                    )
                    record = _load(stage)
                    require(
                        record["name"] == name
                        and sorted(record["order"]) == sorted(METHODS)
                        and set(record["methods"]) == set(METHODS),
                        "Missing method",
                    )
                    for k, event in record["methods"].items():
                        require(0 < event["seconds"] <= CAP, "Exceeded primary clock")
                        old = j * 16
                        if k in RATES:
                            viable = []
                            eligible = []
                            prev = np.array(event["prior"])
                            for i, x in enumerate(event["history"]):
                                z = np.array(x["margins"])
                                decision = authorize(prev, z, old)
                                require(
                                    all(x[f] == v for f, v in decision.items()),
                                    "Wrong verification",
                                )
                                if x["seconds"] <= CAP:
                                    viable.append(i)
                                    if decision["accepted"]:
                                        eligible.append(i)
                            choose = lambda indices: (
                                max(
                                    indices,
                                    key=lambda i: rank(
                                        np.array(event["history"][i]["margins"]), old
                                    ),
                                )
                                if indices
                                else None
                            )
                            require(
                                choose(viable) == event["raw"]
                                and choose(eligible) == event["selected"]
                                and bool(eligible) == event["accepted"],
                                "Wrong checkpoint",
                            )
                            for role in ["raw", "kept"] if eligible else ["raw"]:
                                require(
                                    digest(folder / f"{j}-{k}-{role}.npz")
                                    == event[role + "_hash"],
                                    "Changed checkpoint",
                                )
                        elif k != "dynamic":
                            trial = authorize(
                                np.array(event["prior"]),
                                np.array(event["margins"]),
                                old,
                            )
                            require(
                                all(event[x] == y for x, y in trial.items()),
                                "Wrong receiver decision",
                            )
                        else:
                            require(
                                event["accepted"] == (event["action"] != "preserve")
                                and (
                                    not event["accepted"]
                                    or event["candidates"][event["action"]]["lost"] == 0
                                ),
                                "Unverified write",
                            )
                        if event["accepted"]:
                            versions[k] = j
                        require(event["version"] == versions[k], "Wrong active version")
    return pool


def params(folder, j, method, role):
    with np.load(folder / f"{j}-{method}-{role}.npz", allow_pickle=False) as archive:
        return {k: mx.array(archive[k]) for k in archive.files}


def native_predict(r, k, p, prompts):
    if p is None:
        return r._logits(r._view(prompts).last)
    n = Native(r, k)
    return n.predict(p, n.cache(prompts))


def binary(z):
    require(np.isfinite(z).all(), "Invalid readout")
    return ["A" if x >= 0 else "B" for x in z]


def stream(r, folder, pool, order, panels):
    bank = None
    states = dict.fromkeys(METHODS)
    r._bank = r._active = r._checks = None
    r._events = []
    r._seen = set()
    snapshots = []
    for j, name in enumerate(order):
        events = _load(folder / f"stage-{j}.json")["methods"]
        s = pool[name]
        decision = r.teach(
            s["teach"], checks=s["checks"], verify=checker(s), retain_evidence=True
        )
        # The public version counts evidence events. Ledger version tracks the
        # zero-based active stage, independently checked by validate().
        require(decision["version"] == j + 1, "Wrong evidence event count")
        for field in ("action", "candidates", "protected"):
            require(
                decision[field] == events["dynamic"][field],
                "Changed dynamic decision " + field,
            )
        states["dynamic"] = r._active
        bank = r._bank
        seen = order[: j + 1]
        for k in METHODS:
            if k == "dynamic":
                continue
            e = events[k]
            if k in RATES:
                if e["accepted"]:
                    states[k] = params(folder, j, k, "kept")
            elif e["accepted"]:
                all_rows = flatten([p for key in seen for p in pool[key]["teach"]])
                states[k] = fit_control(r, k, r._view(all_rows))
        stage = dict()
        for k in (*METHODS, "base"):
            outputs = {}
            times = {}
            for task in seen:
                prompts = panels[task]
                t = clock()
                if k in RATES:
                    z = native_predict(r, k, states[k], prompts)
                elif k == "dynamic":
                    trace = r.predict(prompts, trace=True)
                    z = np.array(trace["after"])
                    require(max(trace["relative"]) <= r.cap + 1e-6, "Cap violation")
                elif k == "base":
                    z = r._logits(r._view(prompts).last)
                else:
                    z = control_output(r, k, states[k], r._view(prompts))
                times[task] = clock() - t
                outputs[task] = z.tolist()
            stage[k] = dict(margins=outputs, seconds=times)
        # Locked interventions for attribution. No fitted label or target enters the queries.
        x = r._view(panels[name])
        aux = {}
        for k in RATES:
            p = params(folder, j, k, "raw")
            aux[k + "_raw"] = native_predict(r, k, p, panels[name]).tolist()
        joint = Memory(bank, "joint")
        for mode in ("joint", "compact", "unpaired", "additive", "lexical", "pruned"):
            mem = joint if mode == "joint" else Memory(bank, mode)
            aux[mode] = r._margin(x, mem).tolist()
        aux["direct_raw"] = joint.evidence(x)[0].tolist()
        aux["ungated"] = r._logits(r._apply(x, joint, "ungated")[0]).tolist()
        aux["reversed"] = r._logits(r._apply(x, joint, "reverse")[0]).tolist()
        wrong = np.random.default_rng(6200 + j).permutation(len(bank))
        aux["shuffled"] = r._margin(x, Memory(bank.take(wrong), "joint")).tolist()
        aux["readout_patch"] = r._logits(joint.read(x, r._axis, r.cap)[0]).tolist()
        snapshots.append(dict(stage=stage, aux=aux))
    return snapshots


def score(model, runs, data, cell):
    start = clock()
    pool = validate(runs, data)
    path = runs / cell
    plan = _load(path / "plan.json")
    dest = path / "external.json"
    require(not dest.exists(), "Audit already exists")
    panel = json.loads((data / "sealed.json").read_text())
    require(
        panel.keys() == pool.keys() and all(len(v) == 20 for v in panel.values()),
        "Invalid split",
    )
    results = []
    with DynamicEngram(model, backend="mlx") as r:
        require(r._binding == plan["binding"], "Different model")
        seen = set()
        for k, s in pool.items():
            for rows in (s["teach"], s["checks"], panel[k]):
                r._tokens(flatten(rows), seen)
        # Shuffle each task before inference, then restore pairing for grading.
        rng = np.random.default_rng(902)
        perm = {k: rng.permutation(40) for k in panel}
        panels = {k: [flatten(v)[i] for i in perm[k]] for k, v in panel.items()}
        for b, order in enumerate(plan["schedule"]):
            snapshots = stream(r, path / str(b), pool, order, panels)
            for j, s in enumerate(snapshots):
                for u in s["stage"].values():
                    for task, z in u["margins"].items():
                        u["margins"][task] = np.asarray(z)[
                            np.argsort(perm[task])
                        ].tolist()
                for k, z in s["aux"].items():
                    s["aux"][k] = np.asarray(z)[np.argsort(perm[order[j]])].tolist()
            results.append(snapshots)
            print(cell, "scored stream", b, flush=True)
    _commit(
        dest,
        dict(
            results=results,
            seconds=clock() - start,
            ledger=digest(path / "done.json"),
            panel=_key(panel),
        ),
    )


def flags(z):
    return np.array([a == y for a, y in zip(binary(z), ["A", "B"] * 20, strict=True)])


def both(x):
    return np.all(x.reshape(-1, 2), axis=1)


def tally(runs, data):
    validate(runs, data)
    panel = _key(json.loads((data / "sealed.json").read_text()))
    decisions = Counter()
    rows = []
    audit_time = 0
    fit_time = 0
    setup = 0
    for seed in SEEDS:
        for model in ("qwen", "smol"):
            path = runs / f"{model}-{seed}"
            trial = _load(path / "external.json")
            require(
                trial["panel"] == panel
                and trial["ledger"] == digest(path / "done.json"),
                "Stale scores",
            )
            audit_time += trial["seconds"]
            fit_time += _load(path / "done.json")["seconds"]
            setup += _load(path / "plan.json")["setup"]
            for b, order in enumerate(schedule(seed)):
                series = trial["results"][b]
                for j, name in enumerate(order):
                    events = _load(path / str(b) / f"stage-{j}.json")["methods"]
                    d = series[j]
                    decisions[events["dynamic"]["action"]] += 1
                    rows.append(
                        dict(
                            name=name,
                            model=model,
                            seed=seed,
                            block=b,
                            events=events,
                            aux=d["aux"],
                            paths={
                                k: np.stack(
                                    [
                                        flags(x["stage"][k]["margins"][name])
                                        for x in series[j:]
                                    ]
                                )
                                for k in d["stage"]
                            },
                            query={
                                k: s["seconds"][name] for k, s in d["stage"].items()
                            },
                        )
                    )

    def totals(k, rr):
        x = [r["paths"][k] for r in rr]
        fresh = np.stack([z[0] for z in x])
        end = np.stack([z[-1] for z in x])
        base = np.stack([r["paths"]["base"][0] for r in rr])
        old = [z for z in x if len(z) > 1]
        eligible = sum(int(z[0].sum()) for z in old)
        lost = sum(int((z[0] & ~z[-1]).sum()) for z in old)
        ever = sum(int((z[0] & ~np.all(z, axis=0)).sum()) for z in old)
        e = [r["events"][k] for r in rr if k != "base"]
        return dict(
            immediate=int(both(fresh).sum()),
            final=int(both(end).sum()),
            final_correct=int(end.sum()),
            acquired=int((fresh & ~base).sum()),
            base_losses=int((base & ~end).sum()),
            old_correct=eligible,
            lost_at_end=lost,
            lost_ever=ever,
            kept_new=int((~base & fresh & end).sum()),
            accepted=sum(a["accepted"] for a in e),
            fit=round(sum(a["seconds"] for a in e), 4),
            actual=round(sum(a["audit_elapsed"] for a in e), 4),
            updates=sum(a.get("work", {}).get("updates", 0) for a in e),
            serving=round(sum(r["query"][k] for r in rr), 4),
        )

    groups = {
        "all": rows,
        **{m: [r for r in rows if r["model"] == m] for m in ("qwen", "smol")},
        "mixed": [r for r in rows if r["block"] == 3],
        "bank": [r for r in rows if r["block"] != 3],
    }
    table = {
        m: {k: totals(k, rr) for k in (*METHODS, "base")} for m, rr in groups.items()
    }
    gaps = {}
    for k in (*METHODS, "base"):
        a, b = [np.stack([r["paths"][m][-1] for r in rows]) for m in ("dynamic", k)]
        diff = np.array([int(both(u).sum()) - int(both(v).sum()) for u, v in zip(a, b)])
        blocks = [diff[[r["block"] == n for r in rows]].mean() * 5 for n in range(4)]
        ci = np.percentile(
            [np.mean(z) for z in itertools.product(blocks, repeat=4)], [2.5, 97.5]
        )
        gaps[k] = dict(
            net=int(diff.sum()),
            blocks=blocks,
            ci=ci.tolist(),
            fixed=int((a & ~b).sum()),
            broken=int((~a & b).sum()),
            won=int((diff > 0).sum()),
            lost=int((diff < 0).sum()),
        )
    aux = {
        k: sum(int(both(flags(r["aux"][k])).sum()) for r in rows)
        for k in rows[0]["aux"]
    }
    ok = table["all"]["dynamic"]["lost_ever"] == 0 and all(
        gaps[k]["net"] >= 0.03 * 1280
        and gaps[k]["ci"][0] > 0
        and table["all"]["dynamic"]["immediate"] >= table["all"][k]["immediate"]
        and all(
            table[m]["dynamic"]["final"] > table[m][k]["final"]
            for m in ("smol", "qwen")
        )
        for k in RATES
    )
    return dict(
        decisions=dict(decisions),
        table=table,
        gaps=gaps,
        forced=aux,
        passes=ok,
        setup=setup,
        fit_seconds=fit_time,
        score_seconds=audit_time,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--model")
    p.add_argument(
        "--cell", choices=[f"{m}-{s}" for s in SEEDS for m in ("qwen", "smol")]
    )
    args = p.parse_args()
    if args.cell:
        score(args.model, args.runs, args.data, args.cell)
    else:
        print(json.dumps(tally(args.runs, args.data), indent=2))
