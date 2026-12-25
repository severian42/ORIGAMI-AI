"""Frozen measurement only. Prompt files do not contain targets."""

from data37 import TASKS, SPLITS, read, write, sha
from origami.evolve import Evolve, EvolveConfig
from origami.evolve.synthesis_capture import capture, vocabulary
from pathlib import Path
import argparse, time
import numpy as np


def run(root, model, out, smoke):
    import mlx.core as mx

    mx.set_cache_limit(1024**3)
    start = time.perf_counter()
    out.mkdir(exist_ok=False)
    files = read(root / "data.json")

    def inputs(f):
        if sha(f) != files[str(f.relative_to(root))]:
            raise ValueError("Panel changed")
        return read(f)

    with Evolve(
        model,
        backend="mlx",
        config=EvolveConfig(tokens=6, batch=24, depth=2, candidates=0),
        max_weight_gb=8,
    ) as e:
        info = dict(
            setup=time.perf_counter() - start,
            model=e.profile,
            panels=sha(root / "data.json"),
            files={},
        )
        for task in TASKS:
            keys, seen = set(), set()
            labels = inputs(root / task / "labels.json")
            ids, _ = vocabulary(e, labels, list(reversed(range(len(labels)))))
            for split in SPLITS:
                rows = inputs(root / task / (split + ".json"))
                if smoke:
                    rows = rows[:4]
                forms = ("x", "alt") if split in ("teach", "dev") else ("x",)
                t = time.perf_counter()
                values = []
                for j in range(0, len(rows), 512):
                    values.append(
                        capture(
                            e,
                            rows[j : j + 512],
                            forms,
                            ids,
                            keys,
                            seen,
                            labeled=False,
                            check=True,
                        )
                    )
                f = out / f"{task}-{split}.npz"
                np.savez(
                    f,
                    z=np.concatenate([v[0] for v in values]),
                    h=np.concatenate([v[1] for v in values]),
                    keys=[r["id"] for r in rows],
                )
                info["files"][f.name] = dict(
                    digest=sha(f),
                    stats=[v[2] for v in values],
                    elapsed=time.perf_counter() - t,
                )
                print(
                    task,
                    split,
                    len(rows),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
    info["peak_bytes"] = mx.get_peak_memory()
    info["elapsed"] = time.perf_counter() - start
    write(out / "capture.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "model", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
