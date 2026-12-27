"""Eight-lesson local experiment. Development decisions precede held-out training."""

from pathlib import Path
import hashlib, json, random, sys
from time import perf_counter as clock
from importlib.metadata import version
import numpy as np
from origami import InvariantConsolidator, InvariantMemory
from origami.evolve.consolidate68 import amplitudes
from origami.evolve.engram_memory import targets
from origami.evolve.job import _key

GRID = (0.003, 0.08, 0.35)
KINDS = ("elastic", "joint", "replay", "rigid")


def load(path):
    return json.loads(path.read_text())


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False)


def course(root, name, order):
    data = load(root / (name + ".json"))
    audit = load(root / (name + "-audit.json"))
    data = [data[i] for i in order]
    audit = [audit[i] for i in order]
    book = {
        q: y
        for row in data
        for p in row["pairs"] + row["checks"]
        for q, y in zip(p, "AB")
    }
    prompts = [s for g in audit for p in g for s in p]
    assert (
        len(book) == 256 and len(set(prompts)) == 320 and not set(book) & set(prompts)
    )

    def check(q, y):
        return book[q] == y

    return data, prompts, check


def reset(m):
    while m.version:
        m.rollback()


def trial(m, cfg, data, verify):
    reset(m)
    m._mode, m._anchor, m._guard, m._ridge = cfg
    r = []
    t = clock()
    for g in data:
        q = m.teach(g["pairs"], checks=g["checks"], verify=verify)
        q["elapsed"] = clock() - t
        r.append(q)
    return dict(stages=r, seconds=clock() - t, config=cfg)


def prep(m, data, prompts):
    seen = set()
    m._r._tokens(
        [s for row in data for p in row["pairs"] + row["checks"] for s in p], seen
    )
    return m._capture(prompts, m._r._tokens(prompts, seen))


def dev(m, panels):
    dev = []
    for name in ("intent0", "mixed0"):
        data, prompts, verify = course(panels, name, range(8))
        tape = prep(m, data, prompts)
        for kind in KINDS:
            for ridge in GRID:
                cfg = (kind, "pin" if kind == "rigid" else "cone", "strict", ridge)
                record = trial(m, cfg, data, verify)
                z = m._layer.read(tape, amplitudes(tape, m._weights()))[0]
                hits = (z * targets(len(z)) > 0).reshape(-1, 2)
                dev.append(
                    dict(
                        name=name,
                        mode=kind,
                        ridge=ridge,
                        pairs=int(hits.all(1).sum()),
                        items=int(hits.sum()),
                        margins=z.tolist(),
                        run=record,
                    )
                )

    def score(kind, r):
        rows = [a for a in dev if a["mode"] == kind and a["ridge"] == r]
        return (sum(a["pairs"] for a in rows), sum(a["items"] for a in rows))

    rates = {k: max(GRID, key=lambda r: score(k, r)) for k in KINDS}
    winner = max(("elastic", "joint"), key=lambda k: score(k, rates[k]))
    return dict(
        rates=rates,
        winner=winner,
        summary={k: score(k, rates[k]) for k in KINDS},
        raw=dev,
    )


def configuration(lock, typed):
    mode = lock["winner"]
    r = lock["rates"]

    def arm(k=mode, anchor="cone", gate="strict", rate=None):
        return (k, anchor, gate, r[mode] if rate is None else rate)

    prefix = "typed_" if typed else ""
    arms = {
        "primary": arm(),
        "replay": arm("replay", rate=r["replay"]),
        "fixed": arm("rigid", "pin", rate=r["rigid"]),
        "no_anchor": arm(anchor="none"),
        "pin": arm(anchor="pin"),
    }
    if not typed:
        arms.update(
            pairs=arm(gate="pairs"),
            uncalibrated=arm("plain" if mode == "elastic" else "replay"),
            unprojected_pairs=arm(anchor="none", gate="pairs"),
            open=arm(anchor="none", gate="off"),
        )
    return {prefix + k: v for k, v in arms.items()}


def run(phase, panels, dest, qwen, smol):
    if not __debug__ or phase not in ("dev", "test", "legacy"):
        raise ValueError("Use dev, test or legacy without -O")
    panels = Path(panels)
    dest = Path(dest)
    for model, path in [("qwen", qwen), ("smol", smol)]:
        out = dest / model
        out.mkdir(parents=True, exist_ok=True)
        start = clock()
        common = dict(model=path, backend="mlx")
        if phase == "legacy":
            legacy(common, panels, out, model)
            continue
        with InvariantConsolidator(**common) as m:
            meta = dict(
                setup=clock() - start,
                model=m._identity["model"],
                width=m._layer.width,
                software={k: version(k) for k in ("mlx", "mlx-lm", "numpy")},
            )
            warm, _, check = course(panels, "intent0", range(8))
            t = clock()
            m.teach(warm[0]["pairs"], checks=warm[0]["checks"], verify=check)
            reset(m)
            meta["warm"] = clock() - t
            for typed in [False, True]:
                # One model in memory. Reset every session and bind the feature setting exactly.
                reset(m)
                m._numeric = [8.0, 4.0] if typed else None
                m._initial = np.zeros(m._layer.width + (4096 if typed else 0))
                m._identity.update(features=len(m._initial), numeric=m._numeric)
                key = "typed" if typed else "native"
                if phase == "dev":
                    lock = dev(m, panels)
                    print(
                        model,
                        key,
                        lock["summary"],
                        lock["winner"],
                        lock["rates"],
                        flush=True,
                    )
                    save(out / f"dev-{key}.json", dict(**lock, meta=meta))
                else:
                    evaluate(m, panels, out, key, meta)


def cases():
    for i in range(1, 5):
        for family in ("intent", "mixed"):
            for d in (0, 1):
                yield family + str(i), d
    yield "stall", 0


def evaluate(m, panels, out, key, meta):
    lock = load(out / f"dev-{key}.json")
    assert lock["meta"]["model"] == meta["model"]
    arms = configuration(lock, key == "typed")
    for j, (name, d) in enumerate(cases()):
        target = out / f"{key}-{name}-{d}.json"
        data, prompts, verify = course(panels, name, list(range(8))[:: 1 - 2 * d])
        t = clock()
        tape = prep(m, data, prompts)
        elapsed = clock() - t
        results = {}
        order = list(arms)
        random.Random(68000 + j).shuffle(order)
        for label in order:
            r = trial(m, arms[label], data, verify)
            t = clock()
            r["audit"] = m._trajectory(tape, [40] * 8)
            r["audit_seconds"] = clock() - t
            results[label] = r
        save(
            target,
            dict(
                inputs=_key([data, prompts]),
                lock=_key(lock),
                meta=meta,
                order=order,
                audit_setup=elapsed,
                runs=results,
            ),
        )
        print(
            out.name,
            target.name,
            round(sum(r["seconds"] for r in results.values()), 2),
            round(sum(r["audit_seconds"] for r in results.values()), 2),
            flush=True,
        )


def legacy(common, panels, out, model):
    t = clock()
    with InvariantMemory(**common, lr=0.0015, steps=24) as m:
        meta = dict(setup=clock() - t, model=m._binding["model"])
        for j, (name, d) in enumerate(cases()):
            data, prompts, verify = course(panels, name, list(range(8))[:: 1 - 2 * d])
            t = clock()
            test = m._reader.encode(prompts)
            base = m._reader.predict(test, m._initial).tolist()
            elapsed = clock() - t
            seed = 6780 if name == "stall" else 6801 + d
            # Secondary padding control. Preserve the original 6.7 scores too.
            clock_start = clock()
            batches = [
                m._reader.encode(prompts[i : i + 16])
                for i in range(0, len(prompts), 16)
            ]

            def matched(i):
                return np.concatenate(
                    [m._reader.predict(b, m._weights(i)) for b in batches]
                ).tolist()

            raw_base = matched(0)
            extra_setup = clock() - clock_start
            runs = {}
            for mode in ("invariant", "distill")[:: 1 - 2 * (j % 2)]:
                reset(m)
                m._binding.update(
                    mode=mode, seed=seed, strength=0.1 if mode == "distill" else 0.25
                )
                stages = []
                t = clock()
                for g in data:
                    a = m.teach(
                        g["pairs"], checks=g["checks"], edges=g["edges"], verify=verify
                    )
                    a["elapsed"] = clock() - t
                    stages.append(a)
                elapsed_fit = clock() - t
                t = clock()
                scores = [base] + [
                    m._reader.predict(test, m._weights(i)).tolist() for i in range(1, 9)
                ]
                original_time = clock() - t
                t = clock()
                local = [raw_base] + [matched(i) for i in range(1, 9)]
                runs[mode] = dict(
                    stages=stages,
                    seconds=elapsed_fit,
                    audit=dict(margins=scores),
                    audit_seconds=original_time,
                    matched_margins=local,
                    matched_seconds=clock() - t,
                    seed=seed,
                )
            save(
                out / f"legacy-{name}-{d}.json",
                dict(
                    meta=meta,
                    inputs=_key([data, prompts]),
                    runs=runs,
                    audit_setup=elapsed,
                    matched_setup=extra_setup,
                ),
            )
            print(
                model,
                "legacy",
                name,
                d,
                round(sum(r["seconds"] for r in runs.values()), 2),
                flush=True,
            )


if __name__ == "__main__":
    run(*sys.argv[1:])
