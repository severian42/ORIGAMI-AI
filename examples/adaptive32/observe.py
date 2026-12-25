"""MLX-only raw study. Lock choices in a separate process before scoring new questions."""

import time
from pathlib import Path
import numpy as np
from fit import args, save, sha, SEED, STEPS, METHODS, RATES, Evolve, starter, load
from decide import read, decide, BASE, menus
from panel import Bank, advance, choices, chunks, config
import mlx.core as mx


def restore(e, root, report):
    states = {BASE: e.fold.params}
    if e.profile != report["model"] or set(report["log"]) != set(menus()["all"]):
        raise ValueError("Wrong candidate collection")
    for name, digest in sorted(report["log"].items()):
        meta = root / (name + ".json")
        path = root / (name + ".npz")
        if sha(meta) != digest:
            raise ValueError("Changed training records")
        info = read(meta)
        if sha(path) != info["sha256"] or info["model"] != e.profile:
            raise ValueError("Wrong trial")
        with np.load(path, allow_pickle=False) as z:
            e.fold.restore(dict(z))
        if e.fold.identifier() != info["identifier"]:
            raise ValueError("Changed parameters")
        states[name] = e.fold.params
    return states


def cross(states, name):
    both = states[name]
    base = states[BASE]
    first = min(int(k.split(".")[0]) for k in both)

    def hybrid(early):
        return {
            k: (both[k] if (int(k.split(".")[0]) == first) == early else base[k])
            for k in base
        }

    return {"early": hybrid(True), "late": hybrid(False)}


def score(e, bank, states, rows, labels, trace):
    top = np.zeros((len(states), len(rows)), dtype=np.int32)
    diff = np.zeros_like(top, dtype=np.float32)
    vectors = {}
    net = e.net.model
    for j, (idx, batch) in enumerate(chunks(rows)):
        prefix = bank.prefix(e, batch)
        pos = mx.array([len(x[0]) - 1 for x in batch])
        ii = mx.arange(len(batch))
        if j % 20 == 0:
            print(j * 32, "of", len(rows), flush=True)
        for i, (key, params) in enumerate(states.items()):
            e.fold.assign(params)
            h = advance(net, prefix, bank.cut, bank.cut + 1)
            if key in trace:
                z = np.asarray(h[ii, pos].astype(mx.float32))
                if key not in vectors:
                    vectors[key] = np.empty((len(rows), z.shape[1]), dtype=np.float32)
                vectors[key][idx] = z
            last = net.norm(advance(net, h, bank.cut + 1, len(net.layers)))
            output = e._project(last[ii[:, None], pos[:, None]])
            if j == 0 and key in {BASE, list(states)[-1], "early"}:
                bank.verify(e, batch, output)
            z = output[:, 0]
            pred = mx.where(
                mx.isfinite(z).all(1), mx.argmax(z, axis=1).astype(mx.int32), -1
            )
            margin = z[:, labels[0]] - z[:, labels[1]]
            mx.eval(pred, margin)
            top[i, idx] = np.asarray(pred)
            diff[i, idx] = np.asarray(margin)
    if (
        (top < 0).any()
        or not np.isfinite(diff).all()
        or any(not np.isfinite(v).all() for v in vectors.values())
    ):
        raise ArithmeticError("Nonfinite readout")
    return top, diff, vectors


def observe(a, phase):
    t = time.perf_counter()
    fit = read(a.out / "fit.json")
    if fit["arch"] != a.arch or fit["inputs"] != sha(a.data / "hashes.json"):
        raise ValueError("Different source")
    is_dev = phase == "dev"
    if not is_dev:
        locked = read(a.out / "selection.json")
        if locked != decide(a.out):
            raise ValueError("Invalid development lock")
        selected = locked["ablate"]
    source = load(a.data, phase)
    views = ["dev1", "dev2"] if is_dev else ["dialog", "record", "form"]
    with Evolve(
        a.model,
        backend="mlx",
        config=config(SEED, METHODS[0], RATES[0], STEPS),
        max_weight_gb=8,
    ) as e:
        states = restore(e, a.out, fit)
        if not is_dev:
            states.update(cross(states, selected))
        bank = Bank(e)
        rows, labels = choices(e, source, a.arch, views)
        shape = len(states), len(source), len(views), 2
        trace = set(states) if is_dev else {BASE, selected, "early", "late"}
        top, margin, vec = score(e, bank, states, rows, labels, trace)
        if not is_dev:
            if not np.array_equal(vec["early"], vec[selected]) or not np.array_equal(
                vec["late"], vec[BASE]
            ):
                raise ArithmeticError("Residual substitution check failed")
            del vec["early"], vec["late"]
        path = a.out / (phase + "-hidden.npz")
        with path.open("xb") as stream:
            np.savez(stream, **vec)
        record = dict(
            names=list(states),
            keys=[x.key for x in source],
            gold=[x.correct for x in source],
            views=views,
            labels=labels,
            top=top.reshape(shape).tolist(),
            margin=margin.reshape(shape).tolist(),
            hidden=sha(path),
        )
        old = starter()["validation" if is_dev else "test"]
        controls = [x for k in ("reasoning", "coding", "knowledge") for x in old[k]]
        guard = [(e.tok.encode(x["prompt"]), [labels[0]], None, None) for x in controls]
        record["guard_gold"] = [e.tok.encode(x["answer"])[0] for x in controls]
        record["guard_top"] = score(e, bank, states, guard, labels, set())[0].tolist()
        if not is_dev:
            ordered, _ = choices(e, source, a.arch, ["lines"])
            record["familiar"] = score(e, bank, states, ordered[::2], labels, set())[
                0
            ].tolist()
            record["selection"] = sha(a.out / "selection.json")
        record.update(
            prefix=bank.positions, checks=bank.checks, seconds=time.perf_counter() - t
        )
        save(a.out / (phase + ".json"), record)
    if is_dev:
        save(a.out / "selection.json", decide(a.out))
    print(phase, round(time.perf_counter() - t, 1), flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2 or sys.argv[1] not in ("dev", "eval"):
        raise SystemExit("Choose dev or eval first")
    phase = sys.argv.pop(1)
    observe(args(__doc__), phase)
