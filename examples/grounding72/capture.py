"""Encode unique texts with the frozen models, never calling a topic or policy lookup."""

import sys, json, time
from pathlib import Path
import numpy as np
from origami import LatentComposer
from origami.evolve.attention70 import features


def run(src, dest, backend, *models):
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for name, path in zip(["qwen", "smol"], models, strict=True):
        p = Path(dest) / backend / name
        p.mkdir(exist_ok=False, parents=True)
        t = time.perf_counter()
        with LatentComposer(path, backend=backend) as m:
            costs = {"load": time.perf_counter() - t, "blocks": {}}
            for split in (
                "train",
                "dev",
                "confirm",
                "fresh",
                "learned",
                "old",
                "natural",
            ):
                data = json.loads((Path(src) / (split + ".json")).read_text())
                for key, groups in data.items():
                    if split == "natural" and key.endswith("destination"):
                        continue
                    texts = sum(groups, [])
                    idx = key + "-" + split
                    before = time.perf_counter()
                    ids = m._inputs(texts, set())
                    x = features(m._n, ids)
                    assert len(x) == len(texts) and np.isfinite(x).all()
                    costs["blocks"][idx] = dict(
                        seconds=time.perf_counter() - before,
                        n=len(x),
                        positions=sum(
                            max(map(len, ids[i : i + 16])) * len(ids[i : i + 16])
                            for i in range(0, len(x), 16)
                        ),
                    )
                    np.save(p / (idx + ".npy"), x)
                print(
                    backend, name, split, round(time.perf_counter() - t, 3), flush=True
                )
        (p / "capture.json").write_text(json.dumps(costs))


if __name__ == "__main__":
    run(*sys.argv[1:])
