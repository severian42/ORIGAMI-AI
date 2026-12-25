"""Recount trials and paired skill effects without loading MLX or reading checkpoints."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
from origami.evolve import format_diagnostics

TASKS = ("sst2", "mrpc", "rte", "copa")
METHODS = ("random", "augment", "consistency", "worst", "relational")
SEEDS = (42, 73)


def read(p):
    return json.loads(p.read_bytes())


def check(ok):
    if not ok:
        raise ValueError("Inconsistent study records")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def task_ids(panel):
    return np.array([key.split("-")[0] for key in panel["keys"]])


def exact(doc):
    g = np.array(doc["top"])
    m = np.array(doc["margins"])
    labels = np.array(doc["choices"])
    y = np.array(doc["gold"])[:, None, None] ^ np.arange(2)
    check(
        g.shape == m.shape
        and g.shape[1:] == (len(y), len(doc["views"]), 2)
        and np.isfinite(m).all()
    )
    return g == labels[y]


def macro(hit, ids):
    return float(np.mean([hit[ids == k].mean() for k in TASKS]))


def selection(root, data):
    manifest = read(data / "hashes.json")
    parts = {}
    for split in ("train", "dev", "eval"):
        src = data / f"{split}.json"
        check(manifest[split] == digest(src))
        parts[split] = read(src)
    # GLUE and SuperGLUE row numbers are local to the original split.
    from data import fragments

    train = parts["train"] + parts["dev"]
    check(len({r["key"] for r in train}) == len(train) == 384 + 96)
    check(len({r["key"] for r in parts["eval"]}) == len(parts["eval"]) == 1657)
    seen = set().union(*(fragments(r["text"]) for r in parts["eval"]))
    for row in train:
        words = fragments(row["text"])
        check(not seen.intersection(words))
        seen.update(words)

    d = read(root / "dev/answers.json")
    check(d["views"] == ["dev1", "dev2"])
    check(d["keys"] == [r["key"] for r in parts["dev"]])
    check(d["gold"] == [r["correct"] for r in parts["dev"]])
    check(all(sum(task_ids(d) == k) == 24 for k in TASKS))
    lock = read(root / "locked.json")
    check(lock["source"] == digest(root / "dev/answers.json"))
    values = {
        n: [
            macro(row.all((1, 2)), task_ids(d)),
            macro(row.all(2), task_ids(d)),
            macro(row, task_ids(d)),
        ]
        for n, row in zip(d["names"], exact(d), strict=True)
    }
    check(values == read(root / "dev/scores.json"))
    rates = {
        m: max((0.00003, 0.00012), key=lambda lr: values[f"{m}-17-{lr}"])
        for m in METHODS
    }
    check(rates == lock["selected"])
    best = max(METHODS[:-1], key=lambda k: values[f"{k}-17-{rates[k]}"])
    for n in d["names"][1:]:
        m, seed, lr = n.split("-", 2)
        trial = read(root / "dev" / (n + ".json"))
        check(seed == "17" and m in METHODS and float(lr) in (0.00003, 0.00012))
        check(
            trial["config"]["format_objective"] == m
            and trial["config"]["lr"] == float(lr)
        )
        check(
            trial["work"]["updates"] == 32
            and trial["stats"]["formats"]["distinct"] == 256
        )
    return rates, best


def compare(a, b, ids):
    delta = a.astype(float) - b
    diff = delta.mean(0)
    rng = np.random.default_rng(3117)
    resamples = []
    for t in TASKS:
        d = diff[ids == t]
        resamples.append(d[rng.integers(len(d), size=(10000, len(d)))].mean(1))
    band = np.quantile(np.mean(resamples, axis=0), [0.025, 0.975])
    return dict(
        delta=macro(diff, ids),
        interval=band.tolist(),
        seeds=[macro(x, ids) for x in delta],
        fixed=int((delta > 0).sum()),
        broke=int((delta < 0).sum()),
    )


def recount(root, data):
    rates, best = selection(root, data)
    work = read(root / "work.json")
    check(work["hashes"] == digest(data / "hashes.json"))
    panel = read(root / "eval/answers.json")
    labels = np.array(panel["choices"])
    primary = exact(panel)
    names = panel["names"]
    check(
        names[0] == "base"
        and len(names) == 11
        and panel["views"] == ["dialog", "record", "form"]
    )
    ids = task_ids(panel)
    c = panel["canonical"]
    full = task_ids(c)
    blob = data / "eval.json"
    check(digest(blob) == read(data / "hashes.json")["eval"])
    source = read(blob)
    for block, expected in (
        (c, source),
        (
            panel,
            [
                r
                for k in TASKS
                for r in [x for x in source if x["key"].startswith(k + "-")][:100]
            ],
        ),
    ):
        check(
            block["keys"] == [r["key"] for r in expected]
            and block["gold"] == [r["correct"] for r in expected]
        )
    check(
        [sum(full == k) for k in TASKS] == [872, 408, 277, 100]
        and all(sum(ids == k) == 100 for k in TASKS)
    )
    cc = np.array(c["top"])
    cy = np.array(c["gold"])
    correct = cc == labels[cy]
    gold = np.array(panel["gold"])
    top = np.array(panel["top"])
    margin = np.array(panel["margins"])
    sign = 1 - 2 * gold[:, None, None]
    # Two-pass semantic contrast, diagnostic only. Same underlying choice, changing position.
    oriented = margin * sign * np.array([1, -1])
    common = oriented.mean(-1)
    old = panel["protected"]
    guard = np.array(old["top"]) == np.array(old["gold"])
    check(guard.shape == (11, 96))
    rows = {}
    raw = {}
    matched = {}
    for method in ("base", *METHODS):
        ix = (
            [0, 0]
            if method == "base"
            else [names.index(f"{method}-{seed}-{rates[method]}") for seed in SEEDS]
        )
        stats = []
        for i in ix if method != "base" else []:
            info = read(root / "eval" / (names[i] + ".json"))
            cfg = info["config"]
            check(
                info["work"]["updates"] == 32
                and cfg["batch"] == 16
                and cfg["format_objective"] == method
                and cfg["lr"] == rates[method]
                and cfg["seed"] == SEEDS[len(stats)]
                and cfg["format_weight"] == 0.35
                and info["stats"]["rehearsal"]["lesson_rows"] == 512
            )
            check(
                info["stats"]["formats"]["distinct"] == 256
                and info["stats"]["formats"]["cases"] == 64
            )
            if method != "random":
                controls = (
                    info["model"],
                    info["shared_positions"],
                    info["stats"]["formats"]["distinct"],
                    info["stats"]["rehearsal"]["lesson_rows"],
                )
                check(matched.setdefault(cfg["seed"], controls) == controls)
            stats.append(info)
        ok = primary[ix]
        raw[method] = ok.all((2, 3))
        first = correct[ix]
        mr = full == "mrpc"
        tp = ((cc[ix][:, mr] == labels[1]) & (cy[mr] == 1)).sum(1)
        f1 = 2 * tp / ((cc[ix][:, mr] == labels[1]).sum(1) + (cy[mr] == 1).sum())
        prev = guard[ix]
        hit = top[ix]
        r = dict(
            robust=float(raw[method].mean()),
            by_seed=raw[method].mean(1).tolist(),
            by_task={k: float(raw[method][:, ids == k].mean()) for k in TASKS},
            paired=ok.all(3).mean((0, 1)).tolist(),
            single=float(ok.mean()),
            canonical_macro=float(np.mean([macro(x, full) for x in first])),
            canonical={k: float(first[:, full == k].mean()) for k in TASKS},
            mrpc_f1=float(f1.mean()),
            not_letter=float((~np.isin(hit, labels)).mean()),
            ties=float((margin[ix] == 0).mean()),
            same_first_token=float((hit[:, :, :, 0] == hit[:, :, :, 1]).mean()),
            order_accuracy=ok.mean((0, 1, 2)).tolist(),
            layout_nonletter=(~np.isin(hit, labels)).mean((0, 1, 3)).tolist(),
            two_pass=float((common[ix] > 0).all(2).mean()),
            protected=int(prev.sum()),
            initial=int(guard[0].sum()) * 2,
            lost=int((guard[0] & ~prev).sum()),
            gained=int((~guard[0] & prev).sum()),
            train_seconds=sum(x["seconds"] for x in stats),
            prefix_seconds_if_alone=sum(x["prefix_seconds"] for x in stats),
            allocated_prefix_seconds=sum(
                x["prefix_seconds"] / (1 if method == "random" else 4) for x in stats
            ),
            positions=sum(x["work"]["fit_positions"] for x in stats),
        )
        diag = [
            format_diagnostics(
                margin[i],
                gold,
                np.where(top[i] == labels[0], 0, np.where(top[i] == labels[1], 1, 2)),
            )
            for i in ix
        ]
        check(all(d["robust"] == sum(z) for d, z in zip(diag, raw[method])))
        check(
            np.isclose(
                sum(d["two_read"] for d in diag) / ok.shape[0] / len(gold),
                r["two_pass"],
            )
        )
        r["diagnostics"] = diag
        rows[method] = r
    # The first trial building each cache also performs two extra cached/native
    # comparisons. Retain those charges and check the other grouped runs match.
    for seed in SEEDS:
        runs = [
            read(root / "eval" / f"{k}-{seed}-{rates[k]}.json")
            for k in METHODS
            if k != "random"
        ]
        ordinary = [r["work"] for r in runs if not r["build_prefix"]]
        builder = [r["work"] for r in runs if r["build_prefix"]]
        check(
            len(builder) == 1
            and len(ordinary) == 3
            and all(w == ordinary[0] for w in ordinary)
        )
        for k in ("fit_positions", "vocab_rows"):
            check(builder[0][k] > ordinary[0][k])
    comparisons = {
        k: compare(raw["relational"], v, ids)
        for k, v in raw.items()
        if k != "relational"
    }
    check(
        all(
            np.allclose(
                s,
                [
                    float(raw[n.split("-")[0]][0 if "-42-" in n else 1].mean()),
                    float(primary[i].all(2).mean()),
                    float(primary[i].mean()),
                ],
            )
            for i, n in enumerate(names)
            for s in [read(root / "eval/scores.json")[n]]
        )
    )
    ok = all(
        comparisons[k]["interval"][0] > 0
        and comparisons[k]["delta"] >= 0.02
        and min(comparisons[k]["seeds"]) > 0
        for k in {best, "random", "augment"}
    )
    l, b = rows["relational"], rows[best]
    passed = (
        ok
        and l["canonical_macro"] >= b["canonical_macro"] - 0.01
        and l["protected"] >= b["protected"]
    )
    cost = {}
    for part in ("dev", "eval"):
        d = read(root / part / "answers.json")
        trials = [read(root / part / (n + ".json")) for n in d["names"][1:]]
        check(len(trials) == 10 and len(set(d["names"])) == 11)
        cost[part] = dict(
            fits=len(trials),
            steps=sum(t["work"]["updates"] for t in trials),
            prefix_positions=sum(
                t["shared_positions"] for t in trials if t["build_prefix"]
            ),
            fit_positions=sum(t["work"]["fit_positions"] for t in trials),
            trial_seconds=sum(t["wall"] for t in trials),
            score_seconds=d["seconds"],
            score_prefix_positions=d["prefix_positions"],
            score_checks=d["checks"],
        )
    return dict(
        cost=cost,
        methods=rows,
        comparisons=comparisons,
        exploratory_worst_vs={
            k: compare(raw["worst"], raw[k], ids) for k in ("base", "random", "augment")
        },
        baseline=best,
        rates=rates,
        passed=passed,
        work=work,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(recount(args.root, args.data), indent=2))
