"""Independent external replay after every fit is locked. No teacher enters inference."""

import json, argparse, itertools
from collections import Counter
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import mlx.core as mx
from origami.evolve.job import _key, _load, _commit
from origami.evolve.engram import _rows
from origami.evolve.engram_memory import authorize, rank, targets
from origami.evolve.consolidation_backend import combine
from origami.evolve.relational_gate import Expert, promote
from run import SEEDS, STEPS, RIVAL, POLICIES, CAP, digest, labels, open_session, order


def cells():
    for seed in SEEDS:
        for model in ("qwen", "smol"):
            yield model, seed, f"{model}-{seed}"


def require(value, msg):
    if not value:
        raise ValueError(msg)


def check(data, runs):
    pool = json.loads((data / "teach.json").read_bytes())
    for model, seed, key in cells():
        path = runs / key
        d = _load(path / "done.json")
        require(
            (
                d["seed"],
                d["inputs"],
                d["order"],
                d["steps"],
                d["rival"],
                d["policies"],
                d["cap"],
            )
            == (seed, _key(pool), order(pool, seed), STEPS, RIVAL, list(POLICIES), CAP),
            "Protocol mismatch",
        )
        for b, seq in enumerate(d["order"]):
            for j, name in enumerate(seq):
                f = path / f"{b}-{j}.json"
                require(digest(f) == d["files"][f.name], "Ledger mismatch")
                s = _load(f)
                require(
                    s["name"] == name
                    and sorted(s["schedule"]) == ["arc", "direct", "long"],
                    "Wrong lesson",
                )
                for k in s["schedule"]:
                    require(0 < s[k]["seconds"] <= CAP, "Fit budget")
                for k in ("long", "arc"):
                    e = s[k]
                    require(
                        len(e["attempts"]) == 6
                        and max(a["step"] for a in e["attempts"])
                        == (STEPS if k == "arc" else RIVAL),
                        "Missing trials",
                    )
                    if k == "arc":
                        require(
                            e["selected"]
                            == max(range(6), key=lambda i: e["attempts"][i]["score"]),
                            "Selection mismatch",
                        )
                    else:
                        viable = []
                        for idx, a in enumerate(e["attempts"]):
                            event = authorize(
                                np.array(e["before"]), np.array(a["margins"]), 16 * j
                            )
                            require(
                                all(a[q] == v for q, v in event.items()),
                                "LoRA gate mismatch",
                            )
                            if event["accepted"]:
                                viable.append(idx)
                        require(
                            e["selected"]
                            == (
                                max(
                                    viable,
                                    key=lambda i: rank(
                                        np.array(e["attempts"][i]["margins"]), 16 * j
                                    ),
                                )
                                if viable
                                else None
                            ),
                            "LoRA selection mismatch",
                        )
                    if e["selected"] is not None:
                        file = path / f"{b}-{j}-{k}.npz"
                        require(
                            digest(file) == d["files"][file.name], "Adapter mismatch"
                        )
    return pool


def weights(r, path):
    with np.load(path, allow_pickle=False) as a:
        w = {k: mx.array(v) for k, v in a.items()}
    require(w.keys() == r._reader.state().keys(), "Fold shape")
    return w


def reload(r, l, rec, path, b, j, seed):
    reader = r._reader
    old = lambda part: 0 if part is None else len(part.view)
    previous = (old(r._train), old(r._cal), old(r._guard))
    for f, part in [("_train", "teach"), ("_cal", "calibrate"), ("_guard", "checks")]:
        setattr(r, f, combine(getattr(r, f), reader.encode(_rows(l[part]))))
    w = weights(r, path / f"{b}-{j}-arc.npz")
    z = reader.predict(r._cal, w)
    require(
        np.allclose(
            rank(z, 0),
            rec["arc"]["attempts"][rec["arc"]["selected"]]["score"],
            atol=1e-5,
        ),
        "Changed calibration",
    )
    trial = Expert(r._train.view, r._cal.view, z, w, *previous[:2], seed + j)
    r._experts.append(trial)
    r._events.append({})
    out = r._outputs(r._guard, range(j + 1))
    for policy in POLICIES:
        ledger = rec["arc"]["policies"][policy]
        prior, _, _ = r._decision(policy, r._guard, out)
        limits = [None] if policy.endswith("_plain") else trial.thresholds
        route, after, checks = promote(
            j, policy.removesuffix("_plain"), limits, out[j], prior, previous[2]
        )
        require(
            (route.record() if route else None) == ledger["action"]
            and checks == ledger["checks"],
            "Changed verification",
        )
        require(
            np.allclose(prior, ledger["prior"]) and np.allclose(after, ledger["after"]),
            "Changed protected margins",
        )
        if route:
            r._routes[policy] = (
                [route] if route.threshold is None else [*r._routes[policy], route]
            )
        require(
            [t.record() for t in r._routes[policy]] == ledger["path"], "Wrong branch"
        )
    direct = r._r.teach(
        l["teach"] + l["calibrate"],
        checks=l["checks"],
        verify=labels(l),
        retain_evidence=True,
    )
    require(
        all(
            rec["direct"][k] == direct[k]
            for k in ("action", "candidates", "protected", "version")
        ),
        "Direct gate mismatch",
    )


def score(model, data, runs, cell):
    start = clock()
    pool = check(data, runs)
    path = runs / cell
    plan = _load(path / "done.json")
    seed = plan["seed"]
    dest = path / "audit.json"
    require(not dest.exists(), "Existing results")
    sealed = json.loads((data / "external.json").read_bytes())
    rng = np.random.default_rng(63435)
    perm = {name: rng.permutation(40) for name in sealed}
    prompts = {k: [_rows(rows)[i] for i in perm[k]] for k, rows in sealed.items()}
    result = []
    with open_session(model, seed) as r:
        require(plan["model"] == r._binding, "Model mismatch")
        seen = set()
        for k, l in pool["lessons"].items():
            for pairs in [*l.values(), sealed[k]]:
                r._r._tokens(_rows(pairs), seen)
        for b, seq in enumerate(plan["order"]):
            r._reset()
            m = r._r
            m._events = []
            m._seen = set()
            m._bank = m._checks = m._active = None
            long = None
            stages = []
            for j, name in enumerate(seq):
                rec = _load(path / f"{b}-{j}.json")
                reload(r, pool["lessons"][name], rec, path, b, j, seed)
                if rec["long"]["selected"] is not None:
                    long = weights(r, path / f"{b}-{j}-long.npz")
                stage = {}
                for task in seq[: j + 1]:
                    q = prompts[task]
                    t = clock()
                    batch = r._reader.encode(q)
                    out = r._outputs(batch, range(j + 1))
                    margins = {k: r._decision(k, batch, out)[0] for k in POLICIES}
                    shared = clock() - t
                    base = r._r._logits(batch.view.last)
                    margins["base"] = base
                    t = clock()
                    served = r.predict(q, trace=True)
                    serve = clock() - t
                    require(
                        np.allclose(served["margin"], margins["adaptive"]),
                        "Public prediction mismatch",
                    )
                    t = clock()
                    dm = m.predict(q, trace=True)
                    margins["direct"] = np.array(dm["decision"])
                    direct_time = clock() - t
                    t = clock()
                    x = r._reader.encode(q)
                    margins["long"] = (
                        r._reader.predict(x, long)
                        if long is not None
                        else r._r._logits(x.view.last)
                    )
                    long_time = clock() - t
                    if name == task:
                        for k in (
                            "memory",
                            "lora",
                            "average",
                            "global",
                            "local",
                            "shuffled",
                        ):
                            margins["raw_" + k] = out[j].choose(k)[0]
                    require(
                        all(
                            z.shape == (40,) and np.isfinite(z).all()
                            for z in margins.values()
                        ),
                        "Invalid score",
                    )
                    ix = np.argsort(perm[task])
                    stage[task] = dict(
                        margins={k: z[ix].tolist() for k, z in margins.items()},
                        branch=np.array(served["route"])[ix].tolist(),
                        weight=np.array(served["memory_share"])[ix].tolist(),
                        costs=dict(
                            shared=shared,
                            adaptive=serve,
                            direct=direct_time,
                            long=long_time,
                        ),
                    )
                stages.append(stage)
            print(cell, "checked", b, flush=True)
            result.append(stages)
    _commit(
        dest,
        dict(
            stages=result,
            inputs=_key(sealed),
            ledger=digest(path / "done.json"),
            seconds=clock() - start,
        ),
    )


def hits(z):
    return (np.asarray(z) >= 0) == (targets(40) > 0)


def pairs(c):
    return c.reshape(-1, 2).all(1)


def summarize(data, runs):
    check(data, runs)
    panel = _key(json.loads((data / "external.json").read_bytes()))
    rows = []
    decisions = Counter()
    branches = Counter()
    methods = (*POLICIES, "base", "long", "direct")
    costs = Counter()
    seconds = Counter()
    for model, seed, cell in cells():
        path = runs / cell
        plan = _load(path / "done.json")
        record = _load(path / "audit.json")
        require(
            record["inputs"] == panel
            and record["ledger"] == digest(path / "done.json"),
            "Audit mismatch",
        )
        seconds.update(
            setup=plan["setup"], run=plan["seconds"], audit=record["seconds"]
        )
        for b, seq in enumerate(plan["order"]):
            stream = record["stages"][b]
            for j, task in enumerate(seq):
                log = _load(path / f"{b}-{j}.json")
                for k in ("arc", "long", "direct"):
                    costs["fit_" + k] += log[k]["seconds"]
                for k, v in stream[j][task]["costs"].items():
                    costs["serve_" + k] += v
                decisions[log["arc"]["action"]] += 1
                branches.update(stream[-1][task]["branch"])
                a = {
                    k: v["action"] is not None
                    for k, v in log["arc"]["policies"].items()
                }
                a.update(
                    direct=log["direct"]["action"] != "preserve",
                    long=log["long"]["selected"] is not None,
                    base=False,
                )
                rows.append(
                    dict(
                        block=b,
                        model=model,
                        task=task,
                        seed=seed,
                        accepted=a,
                        path={
                            k: np.stack(
                                [hits(s[task]["margins"][k]) for s in stream[j:]]
                            )
                            for k in methods
                        },
                        raw={
                            k: hits(z)
                            for k, z in stream[j][task]["margins"].items()
                            if k.startswith("raw_")
                        },
                    )
                )

    def measure(rr, k):
        paths = [r["path"][k] for r in rr]
        f = np.stack([p[0] for p in paths])
        g = np.stack([p[-1] for p in paths])
        base = np.stack([r["path"]["base"][0] for r in rr])
        old = [r for r in rr if len(r["path"][k]) > 1]
        risk = np.stack([r["path"][k][0] for r in old])
        survived = np.stack([r["path"][k].all(0) for r in old])
        last = np.stack([r["path"][k][-1] for r in old])
        learned = risk & ~np.stack([r["path"]["base"][0] for r in old])
        return dict(
            immediate=int(pairs(f).sum()),
            final=int(pairs(g).sum()),
            correct=int(g.sum()),
            eligible=int(risk.sum()),
            lost=int((risk & ~survived).sum()),
            end=int((risk & ~last).sum()),
            learned=int(learned.sum()),
            forgotten_fixes=int((learned & ~survived).sum()),
            acquired=int((f & ~base).sum()),
            base_damage=int((base & ~g).sum()),
            accepted=sum(r["accepted"][k] for r in rr),
        )

    groups = dict(
        all=rows,
        **{m: [r for r in rows if r["model"] == m] for m in ("qwen", "smol")},
        **{
            k: [r for r in rows if r["block"] in indices]
            for k, indices in dict(
                bank=[0, 1], clinc=[2, 3], language=[4], constructed=[5]
            ).items()
        },
    )
    table = {g: {k: measure(rr, k) for k in methods} for g, rr in groups.items()}
    indices = np.array(list(itertools.product(range(6), repeat=6)))

    def difference(k1, k2):
        def query(r, k):
            return r["raw"][k] if k.startswith("raw_") else r["path"][k][-1]

        a, b = [np.stack([query(r, k) for r in rows]) for k in (k1, k2)]
        d = (pairs(a).astype(int) - pairs(b)).reshape(len(rows), 20).sum(1)
        clusters = np.array(
            [sum(x for x, r in zip(d, rows) if r["block"] == i) for i in range(6)], int
        )
        interval = np.percentile(clusters[indices].sum(1) / 19.2, [2.5, 97.5])
        return dict(
            net=int(d.sum()),
            ci=interval.tolist(),
            blocks=clusters.tolist(),
            wins=int((a & ~b).sum()),
            losses=int((~a & b).sum()),
        )

    gaps = {k: difference("adaptive", k) for k in methods}
    raw = {
        k: int(pairs(np.vstack([r["raw"][k] for r in rows])).sum())
        for k in rows[0]["raw"]
    }
    joint = table["all"]["adaptive"]
    ok = joint["lost"] == 0 and all(
        gaps[k]["net"] >= 0.03 * 1920
        and gaps[k]["ci"][0] > 0
        and joint["immediate"] >= table["all"][k]["immediate"]
        and all(
            table[m]["adaptive"]["final"] > table[m][k]["final"]
            for m in ["qwen", "smol"]
        )
        for k in ("lora", "memory", "long", "direct")
    )
    return dict(
        table=table,
        gaps=gaps,
        raw=raw,
        raw_gaps={k: difference("raw_local", k) for k in raw},
        decisions=dict(decisions),
        branches=dict(branches),
        time=dict(seconds),
        cost=dict(costs),
        passes=ok,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--model")
    p.add_argument("--cell", choices=[cell for _, _, cell in cells()])
    a = p.parse_args()
    if a.cell:
        score(a.model, a.data, a.runs, a.cell)
    else:
        print(json.dumps(summarize(a.data, a.runs), indent=2))
