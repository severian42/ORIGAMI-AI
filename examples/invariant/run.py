"""Compare matched training methods. The test arm selection reads only development scores."""

import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from panel import (
    TASKS,
    Evolve,
    Bank,
    choices,
    chunks,
    config,
    fit,
    load,
    setup,
    starter,
)

METHODS = ("random", "augment", "consistency", "worst", "relational")
RATES = (0.00003, 0.00012)
STEPS = 32
SEEDS = (42, 73)
HELD = ("dialog", "record", "form")


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def avg(hit, tasks):
    return float(np.mean([hit[tasks == t].mean() for t in TASKS]))


def score(e, bank, runs, rows, labels):
    margin = np.empty((len(runs), len(rows)), dtype=np.float32)
    top = np.empty(margin.shape, dtype=np.int32)
    for j, (idx, group) in enumerate(chunks(rows)):
        cache = bank.prefix(e, group)
        for k, params in enumerate(runs):
            e.fold.assign(params)
            z = bank.suffix(e, group, cache)[0]
            if j == 0 and k in (0, len(runs) - 1):
                bank.verify(e, group, z)
            z = z[:, 0, :]
            v = z[:, labels[0]] - z[:, labels[1]]
            answer = mx.where(
                mx.isfinite(z).all(1), mx.argmax(z, axis=1).astype(mx.int32), -1
            )
            mx.eval(v, answer)
            margin[k, idx] = np.asarray(v)
            top[k, idx] = np.asarray(answer)
        if j % 20 == 0:
            print("Scored", j * 32, "of", len(rows), flush=True)
    if np.any(top < 0):
        raise FloatingPointError("Nonfinite output")
    return margin, top


def evaluate(model, data, arch, trial_dir, split):
    start = time.perf_counter()
    names = ["base"] + sorted(p.stem for p in trial_dir.glob("*.npz"))
    with Evolve(
        model,
        backend="mlx",
        max_weight_gb=8,
        config=config(42, "augment", 0.0001, STEPS),
    ) as e:
        bank = Bank(e)
        runs = [e.fold.params]
        for name in names[1:]:
            with np.load(trial_dir / (name + ".npz"), allow_pickle=False) as w:
                e.fold.restore(dict(w))
            meta = json.loads((trial_dir / (name + ".json")).read_text())
            if e.profile != meta["model"] or e.fold.identifier() != meta["identifier"]:
                raise ValueError("Different weights")
            runs.append(e.fold.params)
        panel = load(data, split)
        if split == "eval":
            sample = [
                x
                for t in TASKS
                for x in [x for x in panel if x.key.startswith(t + "-")][:100]
            ]
            views = HELD
        else:
            sample = panel
            views = ("dev1", "dev2")
        rows, labels = choices(e, sample, arch, views)
        targets = np.array([x.correct for x in sample])
        tasks = np.array([x.key.split("-")[0] for x in sample])
        m, g = score(e, bank, runs, rows, labels)
        m = m.reshape(len(names), len(sample), len(views), 2)
        g = g.reshape(m.shape)
        expected = targets[:, None, None] ^ np.arange(2)
        hit = g == np.take(labels, expected)
        record = dict(
            names=names,
            keys=[x.key for x in sample],
            choices=labels,
            views=views,
            gold=targets.tolist(),
            margins=m.tolist(),
            top=g.tolist(),
        )
        result = {
            name: [avg(h.all((1, 2)), tasks), avg(h.all(2), tasks), avg(h, tasks)]
            for name, h in zip(names, hit)
        }
        if split == "eval":
            order, token = choices(e, panel, arch, ["lines"])
            canon = order[::2]
            mc, gc = score(e, bank, runs, canon, token)
            record["canonical"] = dict(
                keys=[x.key for x in panel],
                gold=[x.correct for x in panel],
                top=gc.tolist(),
                margins=mc.tolist(),
            )
            # Separate protected answer probes, evaluated one first token per prompt.
            protected = starter()["test"]
            controls = [
                (k, x)
                for k in ("reasoning", "coding", "knowledge")
                for x in protected[k]
            ]
            guard = [
                (e.tok.encode(x["prompt"]), [labels[0]], None, None)
                for _, x in controls
            ]
            _, old = score(e, bank, runs, guard, labels)
            record["protected"] = dict(
                skills=[k for k, x in controls],
                gold=[e.tok.encode(x["answer"])[0] for _, x in controls],
                top=old.tolist(),
            )
        record.update(
            seconds=time.perf_counter() - start,
            prefix_positions=bank.positions,
            checks=bank.checks,
        )
        write(trial_dir / "answers.json", record)
        write(trial_dir / "scores.json", result)
        print(split, round(record["seconds"], 2), "seconds", flush=True)
        if split == "dev":
            print(result, flush=True)
        return result


def run(model, arch, data, out):
    out.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    shared = setup(model, data, arch)
    record = dict(
        arch=arch, hashes=digest(data / "hashes.json"), setup=time.perf_counter() - t
    )
    for split in ("dev", "eval"):
        dest = out / split
        dest.mkdir()
        for seed in (17,) if split == "dev" else SEEDS:
            for random_only in (False, True):
                subset = [m for m in METHODS if (m == "random") == random_only]
                candidates = [
                    (method, lr)
                    for method in subset
                    for lr in (RATES if split == "dev" else [selected[method]])
                ]
                random.Random(seed).shuffle(candidates)
                for j, (method, lr) in enumerate(candidates):
                    name = f"{method}-{seed}-{lr}"
                    start = time.perf_counter()
                    with Evolve(
                        model,
                        backend="mlx",
                        max_weight_gb=8,
                        config=config(seed, method, lr, STEPS),
                    ) as e:
                        prefix_start = time.perf_counter()
                        if j == 0:
                            begin = shared[0].positions
                            shared[0].fill(e, shared[1], shared[2])
                            shared_cost = shared[0].positions - begin
                            prefix_seconds = time.perf_counter() - prefix_start
                        meta, snapshot = fit(e, shared)
                        meta.update(
                            model=e.profile,
                            prefix_seconds=prefix_seconds,
                            shared_positions=shared_cost,
                            wall=time.perf_counter() - start,
                            build_prefix=j == 0,
                        )
                        np.savez(dest / (name + ".npz"), **snapshot)
                        write(dest / (name + ".json"), meta)
                        print(name, round(time.perf_counter() - t, 2), flush=True)
            shared[0].store.clear()
        scores = evaluate(model, data, arch, dest, split)
        if split == "dev":
            selected = {
                k: max(RATES, key=lambda lr: scores[f"{k}-17-{lr}"]) for k in METHODS
            }
            write(
                out / "locked.json",
                dict(selected=selected, source=digest(dest / "answers.json")),
            )
            print("Locked", selected, flush=True)
    record.update(seconds=time.perf_counter() - t, train_checks=shared[0].checks)
    write(out / "work.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", choices=["q3", "s3"], default="q3")
    args = p.parse_args()
    run(args.model, args.arch, args.data, args.out)
