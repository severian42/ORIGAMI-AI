"""Prospective learning decisions. This process only reads the training pool."""

import argparse, hashlib, json, random
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from origami import DynamicEngram
from origami.evolve.engram_memory import Memory, authorize, rank, targets
from origami.evolve.job import _commit, _key
from baselines import Native

CAP = 5.0
SEEDS = (621, 827)
STREAMS = [[f"bank{i}{j}" for j in range(4)] for i in range(3)] + [
    ["review", "sender", "question", "edit"]
]
METHODS = ("dynamic", "lora", "engram", "ridge", "text", "direct")
RATES = {"engram": (0.012, 0.004), "lora": (0.002, 0.0007)}


def schedule(seed):
    return [s if seed == SEEDS[0] else s[::-1] for s in STREAMS]


def flatten(pairs):
    return [p for pair in pairs for p in pair]


def checker(s):
    d = {
        p: y
        for role in ("teach", "checks")
        for pair in s[role]
        for p, y in zip(pair, "AB")
    }
    return lambda p, y: d.get(p) == y


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(s):
    f = checker(s)
    for role in ("teach", "checks"):
        for pair in s[role]:
            for p, y in zip(pair, "AB"):
                if not f(p, y) or f(p, "A" if y == "B" else "B"):
                    raise ValueError("Conflicting supervision")


def fit_control(r, method, view):
    if method == "direct":
        return Memory(view, "joint")
    if method == "ridge":
        from origami.evolve.engram_memory import unit

        x = unit(view.pooled)
        return x.T @ np.linalg.solve(x @ x.T + 0.01 * np.eye(len(x)), targets(len(x)))
    if method == "text":
        from origami.evolve.engram_memory import Table

        t = Table(view.cues, 1)
        k = t.lookup(view.cues)
        y = targets(len(view))
        return t, (y > 0) / np.sqrt(k[::2, ::2].sum() + 1e-12) - (y < 0) / np.sqrt(
            k[1::2, 1::2].sum() + 1e-12
        )
    raise ValueError(method)


def control_output(r, method, params, view):
    if params is None:
        return r._logits(view.last)
    if method == "direct":
        return params.evidence(view)[0]
    if method == "ridge":
        from origami.evolve.engram_memory import unit

        return unit(view.pooled) @ params
    if method == "text":
        return params[0].lookup(view.cues) @ params[1]
    raise ValueError(method)


def fit_native(r, method, train, dev, prior, old, seed, t, checkpoints=(8, 16, 32, 48)):
    b = Native(r, method)
    tr = b.cache(train)
    dv = b.cache(dev)
    base = r._net.fold.params
    current = prior
    if prior is None:
        current = base if method == "lora" else None
    if current is None:
        frozen = Native(r, "base")
        before = frozen.predict({}, dv)
    else:
        before = b.predict(current, dv)
    history = []
    safe = raw = None
    try:
        for index, lr in enumerate(RATES[method]):
            warm = prior if index and prior is not None else None
            for step, state, z, grad in b.train(
                tr, dv, seed, lr, warm=warm, checkpoints=checkpoints
            ):
                score = rank(z, old)
                event = authorize(before, z, old)
                elapsed = clock() - t
                history.append(
                    dict(
                        lr=lr,
                        step=step,
                        warm=warm is not None,
                        seconds=elapsed,
                        margins=z.tolist(),
                        grad=grad,
                        **event,
                    )
                )
                if elapsed > CAP:
                    break
                if raw is None or score > raw[0]:
                    raw = (score, state, len(history) - 1)
                if event["accepted"] and (safe is None or score > safe[0]):
                    safe = (score, state, len(history) - 1)
            if clock() - t > CAP:
                break
    finally:
        r._net.fold.assign(base)
    return (
        safe[1] if safe else prior,
        raw[1] if raw else None,
        dict(
            history=history,
            prior=before.tolist(),
            selected=safe[2] if safe else None,
            raw=raw[2] if raw else None,
            accepted=safe is not None,
            work=b.work,
            seconds=max(
                (x["seconds"] for x in history if x["seconds"] <= CAP), default=0.0
            ),
        ),
    )


def fit_stream(r, pool, order, seed, path):
    path.mkdir(mode=0o700)
    active = {k: None for k in METHODS}
    refs = {k: None for k in METHODS}
    train = []
    dev = []
    r._bank = r._checks = r._active = None
    r._seen = set()
    r._events = []
    for stage, name in enumerate(order):
        lesson = pool[name]
        old = len(dev)
        train += flatten(lesson["teach"])
        dev += flatten(lesson["checks"])
        methods = list(METHODS)
        rng = random.Random(seed + sum(map(ord, name)))
        rng.shuffle(methods)
        results = {}
        for k in methods:
            t = clock()
            verify(lesson)
            detail = {}
            previous = active[k]
            if k == "dynamic":
                detail = r.teach(
                    lesson["teach"],
                    checks=lesson["checks"],
                    verify=checker(lesson),
                    retain_evidence=True,
                )
                elapsed = clock() - t
                if elapsed > CAP:
                    raise TimeoutError("Dynamic path exceeded budget")
                accepted = detail["action"] != "preserve"
                active[k] = r._active
                detail.update(accepted=accepted, seconds=elapsed)
                raw = None
            elif k in RATES:
                active[k], raw, detail = fit_native(
                    r, k, train, dev, previous, old, seed + stage, t
                )
                accepted = detail["accepted"]
            else:
                tr = r._view(train)
                dv = r._view(dev)
                before = control_output(r, k, previous, dv)
                candidate = fit_control(r, k, tr)
                z = control_output(r, k, candidate, dv)
                detail = authorize(before, z, old)
                accepted = detail["accepted"]
                if accepted:
                    active[k] = candidate
                detail.update(
                    seconds=clock() - t, prior=before.tolist(), margins=z.tolist()
                )
                if detail["seconds"] > CAP:
                    raise TimeoutError("Control exceeded budget")
            detail["audit_elapsed"] = clock() - t
            if accepted:
                refs[k] = stage
            detail["version"] = refs[k]
            if k in RATES:
                for role, state in (
                    ("kept", active[k] if accepted else None),
                    ("raw", raw),
                ):
                    if state is None:
                        continue
                    f = path / f"{stage}-{k}-{role}.npz"
                    np.savez(f, **{a: np.array(b) for a, b in state.items()})
                    detail[role + "_hash"] = digest(f)
                    detail["params"] = sum(v.size for v in state.values())
            results[k] = detail
        _commit(
            path / f"stage-{stage}.json",
            dict(name=name, order=methods, methods=results),
        )
        print(path.name, stage, name, "locked", flush=True)


def run(model, data, out, seed):
    start = clock()
    out.mkdir(parents=True, mode=0o700)
    pool = json.loads((data / "lessons.json").read_text())
    with DynamicEngram(model, backend="mlx") as r:
        seen = set()
        for s in pool.values():
            verify(s)
            for role in ("teach", "checks"):
                r._tokens(flatten(s[role]), seen)
        _commit(
            out / "plan.json",
            dict(
                binding=r._binding,
                inputs=_key(pool),
                seed=seed,
                schedule=schedule(seed),
                setup=clock() - start,
                cap=CAP,
                rates=RATES,
            ),
        )
        baseline = r._net.fold.identifier()
        for i, order in enumerate(schedule(seed)):
            fit_stream(r, pool, order, seed, out / str(i))
            if r._net.fold.identifier() != baseline:
                raise ValueError("Adapter leaked across streams")
            if clock() - start > 1500:
                raise TimeoutError("Study limit")
    _commit(
        out / "done.json",
        dict(
            seconds=clock() - start,
            files={
                str(p.relative_to(out)): digest(p) for p in out.glob("*/stage-*.json")
            },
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
