"""Offline measurements without target access. Requires local checkpoints."""

import argparse, time, numpy as np
from pathlib import Path
from origami.evolve import Evolve, EvolveConfig
from origami.evolve.context_capture import encode, measure, nuisance, vocabulary
from data38 import read, write, sha, TASKS, SPLITS


def run(root, model, out, smoke):
    import mlx.core as mx

    mx.set_cache_limit(1024**3)
    clk = time.perf_counter()
    out.mkdir(exist_ok=False)
    hashes = read(root / "manifest.json")
    with Evolve(
        model,
        backend="mlx",
        max_weight_gb=8,
        config=EvolveConfig(tokens=6, candidates=0, depth=2, batch=24),
    ) as e:
        ids, _ = vocabulary(e, [" no", " yes"], [1, 0])
        info = dict(
            profile=e.profile,
            setup=time.perf_counter() - clk,
            inputs=sha(root / "manifest.json"),
            files={},
        )
        for t in TASKS:
            keys, seen = set(), set()
            for s in SPLITS:
                path = t + "/" + s + ".json"
                if sha(root / path) != hashes[path]:
                    raise ValueError("Inputs changed")
                rows = read(root / path)
                if smoke:
                    rows = rows[:4]
                if s == "teach":
                    stop = nuisance(rows)
                forms = ("x", "alt") if s in ("teach", "dev") else ("x",)
                flat = encode(e, rows, forms, keys, seen, labeled=False)
                z, h, stats = measure(e, flat, ids, stop, check=True)
                f = out / (t + "-" + s + ".npz")
                np.savez(
                    f,
                    z=z,
                    h=h,
                    ids=[r["id"] for r in rows],
                    groups=[r["group"] for r in rows],
                )
                info["files"][f.name] = dict(stats=stats, sha=sha(f))
                print(t, s, len(rows), round(time.perf_counter() - clk, 2), flush=True)
    info.update(elapsed=time.perf_counter() - clk, peak=mx.get_peak_memory())
    write(out / "capture.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "model", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
