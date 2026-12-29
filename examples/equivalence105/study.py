"""Frozen paired continuation. Training never loads the outside answer key."""

from functools import partial
from pathlib import Path
from time import perf_counter
import argparse
import random
import sys

from origami.unified import ReceiverVerification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "homeostasis102"))
from panels import ALL, DOMAINS, render, load, save, digest
from run import bind, compare

SEEDS = (1051, 1052, 1053)
MODES = ("receiver", "validation_loss", "training_loss")


def prepare(old, previous, windows, tracking, root, clinc):
    course = load(old / "course.json")
    if digest(clinc) != course["sources"]["calls0"] or digest(
        root / "course.json"
    ) != digest(old / "course.json"):
        raise ValueError("Require same CLINC and course")
    prior = load(previous / "prompts.json")
    if (
        digest(previous / "prompts.json")
        != load(previous / "inputs.lock")["prompts.json"]
    ):
        raise ValueError("Changed prior panels")
    if (
        digest(windows / "prompts.json")
        != load(windows / "inputs.lock")["prompts.json"]
    ):
        raise ValueError("Changed 10.3 panel")
    if (
        digest(tracking / "prompts.json")
        != load(tracking / "inputs.lock")["prompts.json"]
    ):
        raise ValueError("Changed 10.4 panel")
    used = set()

    def normalize(text):
        return " ".join(text.casefold().split())

    def exclude(row):
        text = row if isinstance(row, str) else row["prompt"]
        used.add(normalize(text.splitlines()[1]))

    for g in course["data"]:
        if g["skill"] == "calls":
            for r in g["cases"]:
                exclude(r)
    for wave in [load(old / f"wave{i}.json") for i in range(1, 4)] + [
        prior,
        load(windows / "prompts.json"),
        load(tracking / "prompts.json"),
    ]:
        for split in ("teach", "development", "audit", "transfer", "observe"):
            for k, rows in wave.get(split, {}).items():
                if k in DOMAINS:
                    for r in rows:
                        exclude(r)
    data = load(clinc)
    samples = {}
    for split, size in (("train", 9), ("test", 10)):
        for k, (topic, _) in DOMAINS.items():
            for j in (0, 1):
                label = topic + ("_update" if j else "")
                pool = [" ".join(q.split()) for q, t in data[split] if t == label]
                random.Random(f"105-{label}-{split}").shuffle(pool)
                fresh = []
                for text in pool:
                    key = normalize(text)
                    if key not in used and len(text) < 210:
                        fresh.append(text)
                        used.add(key)
                    if len(fresh) == size:
                        break
                if len(fresh) != size:
                    raise ValueError(f"Not enough fresh {label} inputs")
                samples[split, k, j] = fresh

    def case(k, i, j, v, split):
        x = (632 if split == "train" else 665) + i
        if k in DOMAINS:
            name = DOMAINS[k][1]
            a, b = name + ".show()", name + ".update()"
            prompt = [
                f"Select {a} or {b}.",
                f"Use {b} for a change, {a} to read.",
                f"Choose a {name} API call.",
                f"Return one function call. Options are {b} and {a}.",
                f"For read-only requests emit {a}. For changes emit {b}.",
            ][v]
            return dict(
                prompt=f"{prompt} One line only.\n{samples[split,k,j][i]}\nAnswer:",
                answer=(a, b)[j],
            )
        row = render(k, x, j, min(v, 3))
        if v == 4:
            body = {
                "record": f"Shipping log entry {x} is marked {('returned','dispatched')[j]}.",
                "python": f"Starting from x, {('subtract','add')[j]} {x}.",
                "svg": f"Specify a {('circle','square')[j]} of {('radius','side')[j]} {x}.",
            }[k]
            row["prompt"] = row["prompt"].splitlines()[0] + "\n" + body + "\nAnswer:"
        return row

    def panel(start, forms, split="train"):
        return {
            k: [
                case(k, i, j, v, split)
                for i, vs in enumerate(forms, start)
                for v in vs
                for j in random.Random(f"105-{k}-{i}-{split}").sample([0, 1], 2)
            ]
            for k in ALL
        }

    key = panel(0, [(0, 4)] * 10, "test")
    guards = {
        "copy": [
            dict(prompt=f"Copy: 5 => 5\nCopy: {x} =>", answer=str(x))
            for x in range(96, 100)
        ],
        "addition": [
            dict(prompt=f"1 + 3 = 4\n{x} + 3 =", answer=str(x + 3))
            for x in range(96, 100)
        ],
    }
    save(
        root / "prompts.json",
        dict(
            teach=prior["teach"],
            development=panel(0, [(0, 3), (0, 2)]),
            audit=panel(2, [(1,), (2,), (0,), (3,)]),
            transfer=panel(6, [(0, 3), (2, 3), (1, 2)]),
            protected=guards,
            observe={k: [r["prompt"] for r in rows] for k, rows in key.items()},
        ),
    )
    save(root / "outside.json", key)
    save(
        root / "inputs.lock",
        {
            f: digest(root / f)
            for f in (
                "course.json",
                "evolve/runtime.json",
                "prompts.json",
                "outside.json",
            )
        },
    )


def inputs(root):
    for f, h in load(root / "inputs.lock").items():
        if f != "outside.json" and digest(root / f) != h:
            raise ValueError(f"Changed {f}")
    return load(root / "prompts.json")


def parent(old):
    return old / "continuation/parent", load(old / "continuation/refit.json")["digest"]


def fit(model, old, root, mode, seed, backend):
    start = perf_counter()
    data = inputs(root)
    target = root / f"{seed}-{mode}"
    target.mkdir()
    print("Starting", seed, mode, flush=True)
    m, job, _ = bind(model, root, "evolve", backend)
    run = m.open_run(job)
    result = run.consolidate(
        **data,
        parent=parent(old),
        windows=ReceiverVerification(selector=mode),
        policy="relational",
        checkers={k: partial(compare, k) for k in ALL},
        version="course-1",
        replay_pairs=4,
        epochs=3,
        seed=seed,
        lr=0.0003,
        max_updates=36,
        seconds=900,
        min_pairs=0.5,
    )
    export = result.save_verified(target / "bundle") if result.passed else None
    peak = None
    if backend == "mlx":
        import mlx.core as mx

        peak = mx.get_peak_memory()
    elapsed = perf_counter() - start
    save(
        target / "record.json",
        dict(
            sha256=result.sha256,
            bundle=export,
            result=result.report,
            seconds=elapsed,
            peak=peak,
        ),
    )
    print(
        seed,
        mode,
        result.selected_step,
        result.passed,
        result.report["reasons"],
        round(elapsed, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    train = sub.add_parser("fit")
    for name in ("old", "previous", "windows", "tracking", "root", "clinc"):
        prep.add_argument(name, type=Path)
    for name in ("model", "old", "root"):
        train.add_argument(name, type=Path)
    train.add_argument("mode", choices=MODES)
    train.add_argument("seed", choices=SEEDS, type=int)
    train.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    args = vars(p.parse_args())
    (prepare if args.pop("action") == "prepare" else fit)(**args)
