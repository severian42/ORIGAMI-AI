"""Recount sealed arm predictions and bootstrap whole worlds, tasks or templates."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from worlds import read, write, sha, other, grams, SYMBOLS, TASKS
from language import verify, MODELS, receiver
from origami.evolve.dynamics import _words, _values, _programs, _unique


def check(path, name="seal.json"):
    for f, h in read(path / name).items():
        if sha(path / f) != h:
            raise ValueError("Changed file " + f)


def stats(x, rng):
    x = np.asarray(x, float)
    b = rng.integers(0, len(x), (10000, len(x)))
    return dict(
        rate=float(x.mean()), ci=np.quantile(x[b].mean(1), (0.025, 0.975)).tolist()
    )


def results(root):
    rng = np.random.default_rng(3980)
    for name in ("cases", "phrases"):
        check(root / name, "manifest.json")
    for name in ("queries", "fixed", "locked"):
        check(root / name)
    if verify(root) != read(root / "gates.json"):
        raise ValueError("Gate mismatch")

    def targets(task, split):
        p = root / "cases" / task
        a = read(p / (split + ".json"))
        b = read(p / (split + ".truth"))
        if b != [other(task, w) for w in a]:
            raise ValueError("Label mismatch")
        for x, y in zip(a[::2], a[1::2]):
            if any(grams(x, k) != grams(y, k) for k in (1, 2, 3)) or other(
                task, x
            ) == other(task, y):
                raise ValueError("Bad pair")
        return np.array(b)

    fixed = {}
    for task in TASKS:
        arms = {
            p.stem.split("_")[1]: read(p)
            for p in sorted((root / "fixed").glob(task + "_*.json"))
            if "discovery" not in p.name
        }
        fixed[task] = {}
        for split in ("near", "far", "verify", "protect"):
            truth = targets(task, split)
            table = {}
            wins = {}
            for name, arm in arms.items():
                pred = np.array(arm["pred"][split]["y"])
                if pred.shape != truth.shape or not np.isin(pred, [0, 1]).all():
                    raise ValueError("Bad prediction")
                single = pred == truth
                ok = single.reshape(-1, 2).all(1)
                wins[name] = ok.astype(float)
                table[name] = dict(
                    pairs=int(ok.sum()),
                    n=len(ok),
                    correct=int(single.sum()),
                    total=len(truth),
                    dev=arm["fit"]["dev"],
                    fit=arm["fit"]["seconds"],
                    apply=arm["pred"][split]["seconds"],
                )
            for method, good in wins.items():
                table[method]["increment"] = stats(wins["receiver"] - good, rng)
            fixed[task][split] = table
    query = {}
    for task in (*TASKS, "other"):
        a = [read(root / "queries" / (str(i) + ".json")) for i in range(128)]
        rows = [x for x in a if x["task"] == task]
        table = dict(n=len(rows), possible=sum(r["possible"] for r in rows))
        hits = {}
        for method in ("active", "random"):
            arm = [r[method] for r in rows]
            hits[method] = np.array([int(c["identified"]) for c in arm])
            if any(
                len(set(tuple(q["word"]) for q in c["trace"])) != c["checks"]
                or c["checks"] > 20
                for c in arm
            ):
                raise ValueError("Question budget")
            table[method] = dict(
                success=int(hits[method].sum()),
                calls=sum(c["checks"] for c in arm),
                seconds=sum(c["seconds"] for c in arm),
            )
        table["gain"] = stats(hits["active"] - hits["random"], rng)
        query[task] = table
    labels = read(root / "phrases/test.truth")
    assignments = np.full((16, 3), -1, int)
    for i, (g, a) in enumerate(labels):
        assignments[g, a] = i
    if np.any(assignments < 0):
        raise ValueError("Missing language group")
    words = read(root / "cases/route/language.json")
    y = targets("route", "language")
    r = receiver(root)
    program = r.report["program"]
    if not r.accepted:
        raise ValueError("No canonical receiver")
    language = {}
    aggregate = {}
    for model in MODELS:
        gate = read(root / "gates.json")[model]
        by_arm = {}
        with np.load(
            root / "locked" / (model + "-test.npz"), allow_pickle=False
        ) as saved:
            pred = {k: saved[k] for k in saved.files}
        pred["returned"] = (
            pred["chosen"] if gate["accepted"] else np.full(len(labels), -1)
        )
        for key, z in pred.items():
            mapping = z[assignments]
            outcomes = []
            for i, word in enumerate(words):
                acts = [int(mapping[i // 32, j]) for j in word]
                answer = (
                    -1
                    if -1 in acts
                    else r.predict([SYMBOLS[j] for j in acts])["answer"]
                )
                if answer >= 0 and answer != other("route", acts):
                    raise ValueError("Different interpreter")
                outcomes.append(answer)
            correct = np.asarray(outcomes) == y
            by_template = correct.reshape(16, 16, 2).all(2)
            aggregate.setdefault(key, []).append(by_template.mean(1))
            acc = mapping == np.arange(3)
            by_arm[key] = dict(
                commands=int(acc.sum()),
                total=48,
                ordinary=int(acc[:8].sum()),
                contrast=int(acc[8:].sum()),
                all_commands=int(acc.all(1).sum()),
                pairs=int(by_template.sum()),
                n=int(by_template.size),
                by_template=by_template.sum(1).tolist(),
                individual=int(correct.sum()),
                abstentions=outcomes.count(-1),
                answers=outcomes,
            )
        language[model] = dict(gate=gate, metrics=by_arm)
    mean = {m: np.mean(v, 0) for m, v in aggregate.items()}
    summary = {k: stats(v, rng) for k, v in mean.items()}
    for a, b in (("chosen", "text"), ("effects", "ordinary"), ("chosen", "static")):
        summary[a + "-" + b] = stats(mean[a] - mean[b], rng)
    return dict(fixed=fixed, query=query, language=language, summary=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.out, results(a.root))
