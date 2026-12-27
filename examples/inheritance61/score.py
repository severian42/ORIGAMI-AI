"""Locked evaluation in a new process. No training, no selection on external labels."""

import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter
import numpy as np
from data import key, SEEDS
from study import settings, TRACKS
from origami.evolve.episodes import assess, predict, delta, encode, value
from origami.evolve.job import _commit, _load, _key, _open, _eligible
from origami.evolve.inheritance import ACTIONS, verify, decide

CAP = 3.0
RULES = ("predictive", "pilot_ce", "rotate")
FROZEN = ("preserve", "prompt", "calibrate", "text")
COSTS = ("clock", "updates", "horizon")
FIXED = (*ACTIONS, "sft", "sft_replay")


def require(cond, what):
    if not cond:
        raise ValueError(what)


def text(teach, rows):
    """Character TF-IDF over the support text. Fit the vocabulary on teaching only."""

    def grams(row):
        s = (
            " "
            + row["prompt"]
            .removeprefix("Support: ")
            .removesuffix("\nQueue:")
            .casefold()
            + " "
        )
        return Counter(s[i : i + n] for n in (3, 4, 5) for i in range(len(s) - n + 1))

    df = Counter()
    for r in teach:
        df.update(grams(r).keys())
    vocab = {
        g: (i, 1 + math.log((len(teach) + 1) / (1 + c)))
        for i, (g, c) in enumerate(df.items())
    }

    def vec(r):
        x = np.zeros(len(vocab))
        for g, n in grams(r).items():
            if g in vocab:
                i, w = vocab[g]
                x[i] = (1 + math.log(n)) * w
        return x / max(np.linalg.norm(x), 1e-10)

    labels = sorted({r["answer"] for r in teach})
    x = np.stack(
        [np.mean([vec(r) for r in teach if r["answer"] == k], 0) for k in labels]
    )
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)
    return [labels[int(np.argmax(x @ vec(r)))] for r in rows]


def check_run(path, tasks, seed):
    """Reject incomplete sweeps and replay every choice before opening the test split."""
    setup = _load(path / "setup.json")
    done = _load(path / "done.json")
    cfg = settings(seed)
    require(setup["inputs"] == _key(tasks) and cfg == setup["cfg"], "Different inputs")
    parents = {}
    plans = {}
    arms = {}
    for name, s in tasks.items():
        event = _load(path / (name + ".json"))
        if not s["parent"]:
            parents[name] = event
            continue
        plan = _load(path / (name + "-lock.json"))
        require(
            plan["name"] == name
            and event["plan"] == _key(plan)
            and plan["parent"] == s["parent"],
            "Changed plan",
        )
        pilot = plan["pilot"]
        verify(pilot, len(s["teach"]), cfg)
        ce = decide(pilot["readings"], "pilot_ce", cfg["max_norm"])
        require(ce["action"] == plan["ce"], "Wrong control")
        plans[name] = plan
        arms[name] = event["arms"]
        require(
            set(arms[name]) == set(TRACKS)
            and sorted(event["order"]) == sorted(TRACKS)
            and event["work"]["updates"] == 288,
            "Missing arm",
        )
        for arm in arms[name].values():
            best = arm["initial_dev"]
            require(
                len(arm["checkpoints"]) == len(arm["rounds"]) == 4, "Missing checkpoint"
            )
            last = 0.0
            for i, (step, c) in enumerate(zip(arm["rounds"], arm["checkpoints"]), 1):
                new = step["proposed"]
                ok = (
                    value(new) > value(best)
                    and new["both"] >= best["both"]
                    and new["correct"] >= best["correct"]
                    and step["relative_norm"] <= cfg["max_norm"]
                )
                if ok:
                    best = new
                require(
                    assess(s, s["dev"], new["outputs"]) == new
                    and ok == step["promoted"]
                    and best == c["dev"] == step["kept"]
                    and c["work"]["updates"] == 10 * i
                    and last < c["seconds"]
                    and c["round"] == i,
                    "Unreproducible learning curve",
                )
                last = c["seconds"]
    require(
        len(plans) == 12 and len(parents) == 4 and done["work"]["updates"] == 3616,
        "Incomplete sweep",
    )
    return setup, done, parents, plans, arms


def policies(plans, arms):
    """Budget accounting depends only on training measurements."""
    selections = {}
    for name, p in plans.items():
        siblings = sorted(k for k, v in plans.items() if v["parent"] == p["parent"])
        other = siblings[(siblings.index(name) + 1) % len(siblings)]
        require(len(siblings) == 3, "Wrong block")
        choices = {k: k for k in TRACKS}
        choices.update(
            predictive=p["pilot"]["action"],
            pilot_ce=p["ce"],
            rotate=plans[other]["pilot"]["action"],
        )
        cuts = {}
        for budget in COSTS:
            cuts[budget] = {}
            for method, action in choices.items():
                pilot = p["pilot"] if method in RULES else None
                overhead = pilot["seconds"] if pilot else 0
                charge = pilot["work"]["updates"] if pilot else 0
                candidates = arms[name][action]["checkpoints"]
                limit = 3 if pilot or budget == "horizon" else 4
                usable = [
                    c
                    for c in candidates[:limit]
                    if budget != "clock" or overhead + c["seconds"] <= CAP
                ]
                c = usable[-1] if usable else None
                cuts[budget][method] = dict(
                    action=action,
                    tag=c["tag"] if c else "preserve",
                    rounds=c["round"] if c else 0,
                    trial=overhead,
                    updates=charge + (c["work"]["updates"] if c else 0),
                    seconds=overhead + (c["seconds"] if c else 0),
                )
        selections[name] = cuts
    return selections


def score(model, path, data, seed):
    tic = perf_counter()
    tasks = json.loads((data / f"lessons-{seed}.json").read_text())
    setup, done, parents, plans, arms = check_run(path, tasks, seed)
    selections = policies(plans, arms)
    out = path / "external.json"
    require(not out.exists(), "Already scored")
    cfg = setup["cfg"]
    results = {}
    with _open(model, setup["backend"], cfg) as net:
        require(
            setup["model"] == net.profile and setup["base"] == net.fold.identifier(),
            "Wrong model or initialization",
        )
        base = net.fold.snapshot()
        panel = json.loads((data / f"external-{seed}.json").read_text())
        require(panel.keys() == plans.keys(), "Unexpected test tasks")
        all_rows = [
            r
            for s in tasks.values()
            for role in ("teach", "practice", "dev")
            for r in s[role]
        ]
        all_rows.extend(r for rows in panel.values() for r in rows)
        require(
            len({key(r["prompt"]) for r in all_rows}) == len(all_rows), "Text overlap"
        )
        encode(net, all_rows)
        for name, sels in selections.items():
            rows = panel[name]
            s = tasks[name]
            require(
                len(rows) == 48
                and all(
                    a["group"] == b["group"] and a["answer"] != b["answer"]
                    for a, b in zip(rows[::2], rows[1::2])
                ),
                "Incomplete challenge pairs",
            )
            net.fold.restore(base)
            scores = {}
            identifiers = sorted(
                {point["tag"] for u in sels.values() for point in u.values()}
                - {"preserve"}
            )
            for method in (*FROZEN, *identifiers):
                # No test labels or grouping metadata reach any receiver.
                requests = [{"prompt": r["prompt"]} for r in rows]
                start = perf_counter()
                before = dict(net.work)
                if method not in FROZEN:
                    require(
                        len(method) == 64
                        and all(c in "0123456789abcdef" for c in method),
                        "Invalid snapshot",
                    )
                    require(
                        net.fold.load(
                            path / (method + ".safetensors"), audit_digest=method
                        )
                        == method,
                        "Digest mismatch",
                    )
                preds = (
                    text(s["teach"], requests)
                    if method == "text"
                    else predict(
                        net, s, requests, method if method in FROZEN else "full"
                    )
                )
                scores[method] = dict(
                    seconds=perf_counter() - start,
                    work=delta(net, before),
                    result=assess(s, rows, preds),
                )
            results[name] = dict(
                parent=s["parent"], plan=_key(plans[name]), choices=sels, scores=scores
            )
        source = sum(v["source"]["seconds"] for v in parents.values())
        eligible = sum(
            _eligible(v["source"]["dev"], cfg) and v["source"]["effective_norm"] > 0
            for v in parents.values()
        )
        _commit(
            out,
            dict(
                model=net.profile,
                seed=seed,
                panel=_key(panel),
                results=results,
                work=net.work,
                seconds=perf_counter() - tic,
                fit=done,
                setup=setup["seconds"],
                source=source,
                eligible=eligible,
            ),
        )
        print(path.name, "scored", len(results), "targets")


def summarize(runs, data):
    rows = []
    timing = {}
    for seed in SEEDS:
        panel = json.loads((data / f"external-{seed}.json").read_text())
        tasks = json.loads((data / f"lessons-{seed}.json").read_text())
        for model in ("qwen", "smol"):
            path = runs / f"{model}-{seed}"
            setup, done, parents, plans, arms = check_run(path, tasks, seed)
            selections = policies(plans, arms)
            scored = _load(path / "external.json")
            timing[path.name] = {k: v for k, v in scored.items() if k != "results"}
            require(
                scored["panel"] == _key(panel)
                and scored["model"] == setup["model"]
                and scored["seed"] == seed
                and scored["fit"] == done,
                "Wrong audit",
            )
            for name, plan in plans.items():
                z = scored["results"][name]
                require(
                    z["choices"] == selections[name] and z["plan"] == _key(plan),
                    "Changed assignments",
                )
                for v in z["scores"].values():
                    r = v["result"]
                    require(
                        r == assess(tasks[name], panel[name], r["outputs"]),
                        "Grade changed",
                    )
                rows.append(
                    dict(model=model, seed=seed, block=plan["parent"], name=name, **z)
                )

    def per_budget(budget):
        methods = (*TRACKS, *RULES, *FROZEN)

        def item(row, k):
            return row["choices"][budget].get(
                k, dict(tag=k, seconds=0.0, updates=0, rounds=0)
            )

        def grade(row, k):
            return row["scores"][item(row, k)["tag"]]

        def totals(selected, k):
            grades = [grade(r, k) for r in selected]
            points = [item(r, k) for r in selected]
            return dict(
                pairs=sum(v["result"]["both"] for v in grades),
                correct=sum(v["result"]["correct"] for v in grades),
                updates=sum(v["updates"] for v in points),
                seconds=round(sum(v["seconds"] for v in points), 3),
                inference=round(sum(v["seconds"] for v in grades), 3),
                rounds=dict(Counter(v["rounds"] for v in points)),
            )

        groups = {
            "all": rows,
            **{m: [r for r in rows if r["model"] == m] for m in ("qwen", "smol")},
            **{str(s): [r for r in rows if r["seed"] == s] for s in SEEDS},
        }
        tables = {g: {m: totals(rr, m) for m in methods} for g, rr in groups.items()}
        metrics = tables["all"]
        strongest = max(FIXED, key=lambda k: metrics[k]["pairs"])

        def diff(k):
            def flags(m):
                return np.array([grade(row, m)["result"]["flags"] for row in rows])

            a, b = flags("predictive"), flags(k)
            changes = np.all(a.reshape(len(rows), -1, 2), axis=2).astype(int) - np.all(
                b.reshape(len(rows), -1, 2), axis=2
            )
            blocks = [
                changes[[i for i, r in enumerate(rows) if r["block"] == p]].mean()
                for p in sorted({r["block"] for r in rows})
            ]
            samples = [np.mean(x) * 100 for x in product(blocks, repeat=len(blocks))]
            return dict(
                net=int(changes.sum()),
                wins=int((changes > 0).sum()),
                losses=int((changes < 0).sum()),
                fixed=int((a & ~b).sum()),
                broken=int((b & ~a).sum()),
                block_pp=np.round(np.array(blocks) * 100, 3).tolist(),
                ci_pp=np.round(np.percentile(samples, [2.5, 97.5]), 3).tolist(),
            )

        gap = {k: diff(k) for k in methods}
        choices = {}
        best = [max(grade(r, k)["result"]["both"] for k in ACTIONS) for r in rows]
        # Only this horizon compares the prediction with all four outcomes
        # after identical main training. Other budgets include variable trial costs.
        for k in (*RULES, *ACTIONS) if budget == "horizon" else ():
            regret = [top - grade(r, k)["result"]["both"] for top, r in zip(best, rows)]
            choices[k] = dict(
                top=regret.count(0),
                mean_regret=float(np.mean(regret)),
                picks=dict(Counter(item(r, k)["action"] for r in rows)),
            )
        factorial = {}
        if budget == "horizon":
            y = {
                k: np.array([grade(r, k)["result"]["both"] for r in rows])
                for k in ACTIONS
            }
            ties = np.sum(np.stack(list(y.values())) == np.array(best), axis=0)
            for k in choices:
                hit = np.array([grade(r, k)["result"]["both"] for r in rows]) == best
                choices[k]["unique_hits"] = int(np.sum(hit & (ties == 1)))
            factorial["unique"] = int(np.sum(ties == 1))
            factorial["uniform_hits"] = float(np.sum(ties) / 4)
            for label, change in {
                "weights_alone": y["weights"] - y["neither"],
                "examples_alone": y["examples"] - y["neither"],
                "both_vs_neither": y["both"] - y["neither"],
                "interaction": y["both"] - y["weights"] - y["examples"] + y["neither"],
            }.items():
                factorial[label] = dict(
                    gain=int(change.sum()),
                    help=int((change > 0).sum()),
                    hurt=int((change < 0).sum()),
                    tie=int((change == 0).sum()),
                )
        passed = (
            gap[strongest]["net"] >= 0.05 * len(rows) * 24
            and gap[strongest]["ci_pp"][0] > 0
            and gap["pilot_ce"]["net"] > 0
            and all(
                tables[m]["predictive"]["pairs"] > tables[m][strongest]["pairs"]
                for m in ("qwen", "smol")
            )
        )
        return dict(
            tables=tables,
            paired=gap,
            best_fixed=strongest,
            ce_disagreements=sum(
                item(r, "predictive")["action"] != item(r, "pilot_ce")["action"]
                for r in rows
            ),
            ceiling=sum(best) if budget == "horizon" else None,
            factorial=factorial,
            policy=choices,
            success=passed,
        )

    return dict(
        budgets={b: per_budget(b) for b in COSTS},
        timing=timing,
        trials=sum(r["choices"]["clock"]["predictive"]["trial"] for r in rows),
        decisions=len(rows),
        pairs=len(rows) * 24,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("score")
    a.add_argument("model")
    a.add_argument("run", type=Path)
    a.add_argument("data", type=Path)
    a.add_argument("--seed", type=int, required=True, choices=SEEDS)
    a = sub.add_parser("summary")
    a.add_argument("runs", type=Path)
    a.add_argument("data", type=Path)
    args = p.parse_args()
    if args.command == "score":
        score(args.model, args.run, args.data, args.seed)
    else:
        print(json.dumps(summarize(args.runs, args.data), sort_keys=True, indent=2))
