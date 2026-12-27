"""Prospective study. No access to the external panel."""

import argparse, hashlib, json, random
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from origami import AdaptiveConsolidation
from origami.evolve.consolidation_backend import combine
from origami.evolve.engram import _rows
from origami.evolve.engram_memory import authorize, rank
from origami.evolve.relational_gate import MODES
from origami.evolve.job import _key, _commit

SEEDS = (631, 947)
STEPS = 24
RIVAL = 32
CAP = 5.0
POLICIES = (*MODES, "adaptive_plain", "memory_plain", "lora_plain")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def order(data, seed):
    return [b if seed == SEEDS[0] else b[::-1] for b in data["groups"]]


def labels(lesson):
    lookup = {
        s: y for part in lesson.values() for pair in part for s, y in zip(pair, "AB")
    }
    return lambda p, y: lookup.get(p) == y


def open_session(model, seed):
    r = AdaptiveConsolidation(model, backend="mlx", steps=STEPS, seed=seed)
    r._modes = POLICIES
    r._reset()
    return r


def fit_rival(r, lesson, index, seed, prev):
    """More steps for the standalone LoRA. All six calibration pairs also teach."""
    t = clock()
    reader = r._reader
    prior, train, guard = prev
    old = 0 if guard is None else len(guard.view)
    r._validate(lesson, labels(lesson))
    train = combine(train, reader.encode(_rows(lesson["teach"] + lesson["calibrate"])))
    guard = combine(guard, reader.encode(_rows(lesson["checks"])))
    before = reader.predict(guard, prior) if prior else r._r._logits(guard.view.last)
    history = []
    best = None
    for lr, warm in ((0.002, False), (0.0007, prior is not None)):
        init = prior if warm else reader.state()
        for p, z, event in reader.fit(train, guard, init, seed + index, lr, RIVAL):
            report = authorize(before, z, old)
            history.append(dict(event, warm=warm, margins=z.tolist(), **report))
            if report["accepted"]:
                score = rank(z, old)
                if best is None or score > best[0]:
                    best = (score, p, len(history) - 1)
    return (best[1] if best else prior, train, guard), dict(
        selected=best[2] if best else None,
        before=before.tolist(),
        attempts=history,
        seconds=clock() - t,
    )


def save(reader, path, p):
    np.savez(path, **{k: np.array(v, copy=True) for k, v in p.items()})


def run(model, folder, out, seed):
    t = clock()
    pool = json.loads((folder / "teach.json").read_bytes())
    out.mkdir(mode=0o700, parents=True)
    with open_session(model, seed) as r:
        setup = clock() - t
        base = r._r._net.fold.identifier()
        seen = set()
        for l in pool["lessons"].values():
            for rows in l.values():
                r._r._tokens(_rows(rows), seen)
        files = {}
        for i, seq in enumerate(order(pool, seed)):
            r._reset()
            m = r._r
            m._events = []
            m._seen = set()
            m._bank = m._checks = m._active = None
            prev = (None, None, None)
            for j, name in enumerate(seq):
                sample = pool["lessons"][name]
                schedule = ["arc", "long", "direct"]
                random.Random(seed + 37 * i + j).shuffle(schedule)
                rec = dict(name=name, schedule=schedule)
                for k in schedule:
                    if k == "arc":
                        rec[k] = r.teach(
                            sample["teach"],
                            calibrate=sample["calibrate"],
                            checks=sample["checks"],
                            verify=labels(sample),
                        )
                    elif k == "long":
                        # The shared split validation has already established disjointness.
                        saved = r._seen
                        r._seen = set()
                        try:
                            prev, rec[k] = fit_rival(r, sample, j, seed, prev)
                        finally:
                            r._seen = saved
                    else:
                        rec[k] = m.teach(
                            sample["teach"] + sample["calibrate"],
                            checks=sample["checks"],
                            verify=labels(sample),
                            retain_evidence=True,
                        )
                    if not 0 < rec[k]["seconds"] <= CAP:
                        raise TimeoutError((k, rec[k]["seconds"]))
                if r._r._net.fold.identifier() != base:
                    raise ValueError("Leaked weights")
                for k, w in [
                    ("arc", r._experts[-1].weights),
                    ("long", prev[0] if rec["long"]["selected"] is not None else None),
                ]:
                    if w is not None:
                        path = out / f"{i}-{j}-{k}.npz"
                        save(r._reader, path, w)
                        files[path.name] = digest(path)
                path = out / f"{i}-{j}.json"
                _commit(path, rec)
                files[path.name] = digest(path)
            print(i, "locked", round(clock() - t, 2), flush=True)
        _commit(
            out / "done.json",
            dict(
                model=r._binding,
                seed=seed,
                setup=setup,
                seconds=clock() - t,
                order=order(pool, seed),
                inputs=_key(pool),
                files=files,
                steps=STEPS,
                rival=RIVAL,
                cap=CAP,
                policies=list(POLICIES),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    a = p.parse_args()
    run(a.model, a.data, a.out, a.seed)
