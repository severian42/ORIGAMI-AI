"""Evaluate all distinct, locked decisions without reading evaluation labels."""

from catalog import panel, read, write, digest, SEEDS
from fit import features, prefix, config, Evolve, mx, advance, _pads
from extract import guards, Bank
from pathlib import Path
import argparse, time
import numpy as np


def branches(e, lock, root, spec):
    state = {"base": e.fold.params}
    mapping = {}
    _, eval_dev, y, stages, base, meta = features(e, spec)
    for seed in SEEDS:
        d = root / str(seed)
        mapping[str(seed)] = {}
        setup = read(d / "setup.json")
        if meta["profile"] != setup["profile"] or setup["ids"] != meta["ids"]:
            raise ValueError("Wrong checkpoint")
        np.testing.assert_array_equal(base, np.array(setup["base"]))
        for k, case in lock[str(seed)].items():
            step = case["block"]
            mode = case["choice"]
            name = f"{seed}-{mode}-{step}" if step else "base"
            mapping[str(seed)][k] = name
            if not step:
                if case["receipt"]["checkpoint"] != setup["initial"]:
                    raise ValueError("Changed frozen decision")
                continue
            path = d / mode / f"{step}.npz"
            record = read(d / mode / f"{step}.json")
            if (
                digest(path) != case["sha256"]
                or record["identifier"] != case["receipt"]["checkpoint"]
            ):
                raise ValueError("Unbound decision")
            if name in state:
                continue
            with np.load(path, allow_pickle=False) as f:
                e.fold.restore(dict(f))
            if e.fold.identifier() != record["identifier"]:
                raise ValueError("Different adapter")
            np.testing.assert_array_equal(
                eval_dev(len(stages), len(y)), np.array(record["z"])
            )
            state[name] = e.fold.params
    e.fold.assign(state["base"])
    return state, mapping, meta


def evaluate(e, data, lock, root, out, setup):
    start = time.perf_counter()
    spec = panel(data, "run")
    rows = panel(data, "inputs")
    state, mapping, meta = branches(e, lock, root, spec)
    ids = mx.array(meta["ids"])
    net = e.net.model
    cut = len(net.layers) - 4
    seq = [e.tok.encode(t) for r in rows for t in r["x"]]
    known = {
        tuple(e.tok.encode(t)) for r in spec["train"] + spec["dev"] for t in r["x"]
    }
    if any(tuple(s) in known or not 0 < len(s) <= 256 for s in seq):
        raise ValueError("Leakage or invalid test length")
    order = sorted(range(len(seq)), key=lambda j: len(seq[j]))
    obs = {name: np.zeros((len(seq), len(meta["ids"])), np.float32) for name in state}
    raw = {name: np.zeros(len(seq), np.int32) for name in state}
    clock = {k: 0.0 for k in state}
    prep = time.perf_counter() - start
    prefill = 0.0
    positions = 0
    for j in range(0, len(seq), 32):
        t = time.perf_counter()
        ix = order[j : j + 32]
        x, length = _pads([seq[i] for i in ix])
        if x.shape[1] < 17:
            x = mx.pad(x, [(0, 0), (0, 17 - x.shape[1])])
        h = prefix(net, x, cut)
        positions += x.size
        loc = (mx.arange(len(ix)), length - 1)
        prefill += time.perf_counter() - t
        for key, params in state.items():
            t = time.perf_counter()
            e.fold.assign(params)
            z = advance(net, h, cut, len(net.layers))
            scores = e._project(net.norm(z[loc]))
            if not mx.isfinite(scores).all().item():
                raise ArithmeticError("Nonfinite result")
            obs[key][ix] = np.asarray(scores[:, ids])
            raw[key][ix] = np.asarray(mx.argmax(scores, 1))
            clock[key] += time.perf_counter() - t
            if j == 0 and key in ("base", list(state)[-1]):
                # Same padding, precision and batch shape in the independent pass.
                full = e._project(net(x)[loc])
                np.testing.assert_array_equal(np.asarray(full[:, ids]), obs[key][ix])
                np.testing.assert_array_equal(np.asarray(full.argmax(1)), raw[key][ix])
        if j % 512 == 0:
            print(
                root.name,
                len(state),
                j,
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    guard_start = time.perf_counter()
    bank = Bank(e)
    old = [
        (e.tok.encode(r["prompt"]), e.tok.encode(r["answer"])) for r in guards()[-96:]
    ]
    prior = {k: [] for k in state}
    for j in range(0, len(old), 8):
        part = old[j : j + 8]
        h = bank.prefix(e, part)
        for k, params in state.items():
            e.fold.assign(params)
            z, _ = bank.suffix(e, part, h)
            if not mx.isfinite(z).all().item():
                raise ArithmeticError("Nonfinite protected scores")
            if j == 0 and k in ("base", list(state)[-1]):
                bank.verify(e, part, z)
            prior[k].extend(
                [v[: len(r[1])] for r, v in zip(part, np.asarray(z.argmax(2)).tolist())]
            )
    e.fold.assign(state["base"])
    np.savez(out / "scores.npz", **obs, **{k + "#raw": v for k, v in raw.items()})
    write(
        out / "eval.json",
        dict(
            assignments=mapping,
            ids=meta["ids"],
            inputs=digest(data / "inputs.json"),
            protected=prior,
            old=[r[1] for r in old],
            score=digest(out / "scores.npz"),
            setup=setup,
            prefill=prefill,
            prep=prep,
            positions=int(positions),
            clock=clock,
            guard_seconds=time.perf_counter() - guard_start,
            elapsed=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("arch", choices=["q3", "s3"])
    p.add_argument("panels", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    if digest(a.root / "locked.json") != read(a.root / "lock-hash.json")["sha256"]:
        raise ValueError("Decision lock changed")
    decisions = read(a.root / "locked.json")[a.arch]
    for task, lock in decisions.items():
        root = a.root / a.arch / task
        directory = root / "evaluation"
        if (directory / "eval.json").exists():
            raise FileExistsError("Refusing to overwrite existing results")
        directory.mkdir()
        t = time.perf_counter()
        with Evolve(
            a.model, backend="mlx", config=config(SEEDS[0]), max_weight_gb=8
        ) as e:
            evaluate(e, a.panels / task, lock, root, directory, time.perf_counter() - t)
