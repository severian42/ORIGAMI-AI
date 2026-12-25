"""Score only locked checkpoints. The labels stay closed until every panel is complete."""

from lock36 import load, selections, frames
from panel36 import TASKS, SEEDS, ARCH, panel, digest, read, write
from trial36 import Evolve, config, memory, features, prefix, advance, mx
from fit import _pads
from extract import guards
from pathlib import Path
import numpy as np
import time, argparse


def assignment(plans):
    jobs = {}
    used = {}
    for seed, job in plans.items():
        jobs[seed] = {}
        for name, record in selections(job).items():
            c = record["choice"]
            epoch = c["updates"] // 8
            key = f"{seed}-{epoch}" if epoch else "base"
            if c["lost"]:
                raise ValueError("Selected a rejected checkpoint")
            used.setdefault(key, set()).add(c["form"])
            jobs[seed][name] = [key, c["form"]]
    used.setdefault("base", set()).update((0, 1))
    return jobs, used


def restore(e, used, plans, folder, data):
    init = e.fold.params
    state = {"base": init}
    spec = panel(data, "run")
    _, observe, check, meta = features(e, spec)
    base = observe()
    for s, job in plans.items():
        d = folder / s
        fs, cost = frames(d, data, int(s))
        setup = read(d / "setup.json")
        if (
            setup["profile"] != e.profile
            or setup["ids"] != meta["ids"]
            or job["cost"] != cost
        ):
            raise ValueError("Wrong model or run")
        if [f.fingerprint() for f in fs] != job["policies"]["adaptive"]["receipt"][
            "frames"
        ]:
            raise ValueError("Wrong development data")
        np.testing.assert_array_equal(base, fs[0].scores)
        for f in fs[1:]:
            key = f"{s}-{f.updates//8}"
            if key not in used:
                continue
            with np.load(d / f"{f.updates//8}.npz", allow_pickle=False) as z:
                e.fold.restore(dict(z))
            if e.fold.identifier() != f.checkpoint:
                raise ValueError("Wrong state")
            np.testing.assert_array_equal(observe(), f.scores)
            state[key] = e.fold.params
    e.fold.assign(init)
    if set(state) != set(used):
        raise ValueError("Missing state")
    return state, meta, spec


def evaluate(e, plans, folder, data, out, setup, seal):
    start = time.perf_counter()
    jobs, used = assignment(plans)
    state, meta, spec = restore(e, used, plans, folder, data)
    rows = panel(data, "inputs")
    ids = mx.array(meta["ids"])
    seq = [[[e.tok.encode(t) for t in r[k]] for k in ("x", "alt")] for r in rows]
    seen = {
        tuple(e.tok.encode(t))
        for r in spec["train"] + spec["dev"]
        for t in r["x"] + r["alt"]
    }
    if any(
        tuple(q) in seen or not 0 < len(q) <= 1024
        for r in seq
        for pair in r
        for q in pair
    ):
        raise ValueError("Overlapping or invalid prompts")
    widths = [max(17, max(len(q) for pair in r for q in pair)) for r in seq]
    order = sorted(range(len(rows)), key=widths.__getitem__)
    net = e.net.model
    cut = len(net.layers) - 4
    observations = {
        f"{key}.{j}": np.zeros((len(rows), 2, len(ids)), np.float32)
        for key in state
        for j in used[key]
    }
    clock = {k: 0.0 for k in observations}
    prefix_time = [0.0, 0.0]
    positions = 0
    bind = time.perf_counter() - start
    for off in range(0, len(order), 16):
        ix = order[off : off + 16]
        width = widths[ix[-1]]
        positions += 2 * len(ix) * width
        for form in (0, 1):
            t = time.perf_counter()
            x, n = _pads([q for i in ix for q in seq[i][form]])
            if x.shape[1] < width:
                x = mx.pad(x, [(0, 0), (0, width - x.shape[1])])
            h = prefix(net, x, cut)
            loc = (mx.arange(len(n)), n - 1)
            prefix_time[form] += time.perf_counter() - t
            for key, params in state.items():
                if form not in used[key]:
                    continue
                name = f"{key}.{form}"
                t = time.perf_counter()
                e.fold.assign(params)
                z = advance(net, h, cut, len(net.layers))
                values = np.asarray(e._project(net.norm(z[loc]))[:, ids])
                if not np.isfinite(values).all():
                    raise ArithmeticError("Invalid response")
                observations[name][ix] = values.reshape(len(ix), 2, len(ids))
                clock[name] += time.perf_counter() - t
                if off == 0:
                    full = np.asarray(e._project(net(x)[loc])[:, ids])
                    np.testing.assert_array_equal(full, values)
        if off % 160 == 0:
            print(
                folder.name,
                off,
                len(state),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    e.fold.assign(state["base"])
    t = time.perf_counter()
    probe, gold, gpos = memory(e, guards()[-96:])
    guard_setup = time.perf_counter() - t
    times = {}
    protected = {}
    for key, v in state.items():
        t = time.perf_counter()
        e.fold.assign(v)
        protected[key] = probe(check=True)
        times[key] = time.perf_counter() - t
    e.fold.assign(state["base"])
    with (out / "scores.npz").open("xb") as h:
        np.savez(h, **observations)
    write(
        out / "eval.json",
        dict(
            assignments=jobs,
            inputs=digest(data / "inputs.json"),
            profile=e.profile,
            ids=meta["ids"],
            seal=seal,
            scores=digest(out / "scores.npz"),
            gold=gold,
            protected=protected,
            guard_setup=guard_setup,
            guard_positions=gpos,
            guard_seconds=times,
            clock=clock,
            prefix=prefix_time,
            positions=positions,
            setup=setup,
            bind=bind,
            seconds=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("arch", choices=ARCH)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    if a.arch == "s3":
        # Bound the pool of unused MLX buffers on the larger checkpoint.
        mx.set_cache_limit(1024**3)
    lock = load(a.root)[a.arch]
    seal = read(a.root / "seal.json")["sha"]
    for task in TASKS:
        folder = a.root / a.arch / task
        target = folder / "evaluation"
        if (target / "eval.json").exists():
            if read(target / "eval.json")["seal"] != seal:
                raise ValueError("Different experiment")
            continue
        target.mkdir()
        t = time.perf_counter()
        with Evolve(
            a.model, backend="mlx", config=config(SEEDS[0]), max_weight_gb=8
        ) as e:
            evaluate(
                e,
                lock[task],
                folder,
                a.root / "cases" / task,
                target,
                time.perf_counter() - t,
                seal,
            )
