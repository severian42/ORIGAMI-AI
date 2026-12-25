"""Use a separate development lock for each backbone, then evaluate new fits."""

import sys, time
from pathlib import Path
import numpy as np
from prepare import prompt, load, read, write, digest, V
from curriculum_run import (
    EXTRA,
    METHODS,
    SEEDS,
    STEPS,
    RATES,
    fit,
    cfg,
    Evolve,
    starter,
    Bank,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adaptive32"))
from observe import cross, score, BASE


def restore(e, a, seed, choices):
    root = a.out / str(seed)
    report = read(root / "fit.json")
    if (
        report["model"] != e.profile
        or report["arch"] != a.arch
        or report["inputs"] != digest(a.data / "manifest.json")
        or set(report["log"]) != set(choices)
    ):
        raise ValueError("Incompatible trials")
    out = {}
    for name in choices:
        path = root / (name + ".npz")
        meta = root / (name + ".json")
        info = read(meta)
        if (
            digest(meta) != report["log"][name]
            or info["sha256"] != digest(path)
            or info["model"] != e.profile
            or info["config"]["seed"] != (33 if seed == "33sum" else seed)
        ):
            raise ValueError("Changed trial")
        with np.load(path, allow_pickle=False) as z:
            e.fold.restore(dict(z))
        if e.fold.identifier() != info["identifier"]:
            raise ValueError("Changed parameters")
        out[name] = e.fold.params
    return out


def decide(root):
    d = read(root / "dev.json")

    def rank(k):
        good = np.array(d["top"][k]) == d["expected"]
        return (
            int(good.reshape(-1, 2).all(1).sum()),
            int(good.sum()),
            -int(k.split("-")[1]),
        )

    best = {
        m: max([f"{m}-{i}" for i in range(len(RATES))], key=rank)
        for m in METHODS + EXTRA
    }
    return dict(
        hashes=[
            digest(root / "dev.json"),
            digest(root / "33/fit.json"),
            digest(root / "33sum/fit.json"),
        ],
        best=best,
        rival=max(METHODS[:4], key=lambda m: rank(best[m])),
        scores={k: list(rank(k)[:2]) for k in d["top"] if k != BASE},
    )


def evaluate(a):
    dev = a.phase == "select"
    if not dev:
        lock = read(a.out / "lock.json")
        if lock != decide(a.out):
            raise ValueError("Invalid development lock")
        trials = [(m, int(k.split("-")[1])) for m, k in lock["best"].items()]
        for seed in SEEDS:
            if not (a.out / str(seed) / "fit.json").exists():
                fit(a, seed, trials.copy(), STEPS)
    t = time.perf_counter()
    with Evolve(
        a.model,
        backend="mlx",
        config=cfg("staged", 33, RATES[0], STEPS),
        max_weight_gb=8,
    ) as e:
        bank = Bank(e)
        states = {BASE: e.fold.params}
        if dev:
            states.update(
                restore(
                    e, a, 33, [f"{m}-{i}" for m in METHODS for i in range(len(RATES))]
                )
            )
            states.update(
                restore(e, a, "33sum", [f"{m}-{i}" for m in EXTRA for i in range(2)])
            )
        else:
            for seed in SEEDS:
                current = restore(e, a, seed, lock["best"].values())
                selected = {m: current[k] for m, k in lock["best"].items()}
                selected.update(cross({BASE: states[BASE], **selected}, "intrinsic"))
                selected.update(
                    {
                        "path_" + k: v
                        for k, v in cross(
                            {BASE: states[BASE], **selected}, "path"
                        ).items()
                    }
                )
                states.update({f"{m}.{seed}": v for m, v in selected.items()})
        rows = []
        pan = []
        expected = []
        ids = {k: e.tok.encode(k, add_special_tokens=False) for k in V}
        if (
            any(len(t) != 1 for t in ids.values())
            or len(set(t[0] for t in ids.values())) != 9
        ):
            raise ValueError("Need 9 distinct single tokens")

        def add(text, y, name):
            q = e.tok.encode(text, add_special_tokens=False)
            if not 0 < len(q) < e.cfg.max_length:
                raise ValueError("Context overflow")
            rows.append((q, [y]))
            expected.append(y)
            pan.append(name)

        for name in (
            ["dev"]
            if dev
            else ["single", "held", "long", "public1", "public2", "public3"]
        ):
            for r in load(a.data, name):
                add(prompt(r["text"], a.arch), ids[r["answer"]][0], name)
        if not dev:
            for name in ("reasoning", "coding", "knowledge"):
                for r in starter()["test"][name]:
                    add(
                        r["prompt"],
                        e.tok.encode(r["answer"], add_special_tokens=False)[0],
                        "old",
                    )
        trace = (
            set()
            if dev
            else {
                k
                for k in states
                if k.split(".")[0] not in ("early", "late", "path_early", "path_late")
            }
        )
        top, _, vec = score(e, bank, states, rows, [x[0] for x in ids.values()], trace)
        rec = dict(
            model=e.profile,
            arch=a.arch,
            inputs=digest(a.data / "manifest.json"),
            panel=pan,
            expected=expected,
            digits=ids,
            top={k: v.tolist() for k, v in zip(states, top)},
            prefix_positions=bank.positions,
            checks=bank.checks,
            seconds=time.perf_counter() - t,
        )
        if dev:
            write(a.out / "dev.json", rec)
            write(a.out / "lock.json", decide(a.out))
        else:
            path = a.out / "hidden.npz"
            with path.open("xb") as f:
                np.savez(f, **{k: v[:400] for k, v in vec.items()})
            rec.update(
                hidden=digest(path),
                lock=digest(a.out / "lock.json"),
                fits=[digest(a.out / str(s) / "fit.json") for s in SEEDS],
            )
            write(a.out / "test.json", rec)
