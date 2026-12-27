"""Actual frozen receiver calls for all candidates. Keep full vocabulary readout records."""

import sys, time, json
from pathlib import Path
import numpy as np
from study import order
from origami import LatentComposer
from origami.evolve.operator71 import _route

NAMES = [" Alice", " Bob", " Tom", " Lucy"]


def run(folder, backend, model, path):
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    root = folder / model
    t = time.perf_counter()
    with LatentComposer(path, backend=backend) as m:
        load = time.perf_counter() - t
        start = time.perf_counter()
        book = dict(
            load=load, selection=m.calibrate(), calibration=time.perf_counter() - start
        )
        for tag in ("00", "01", "10", "11"):
            d = root / tag
            (d / "native").mkdir(exist_ok=False)
            for split in ("dev", "confirm", "fresh", "learned", "old"):
                layout = order(tag)
                output = {}
                with np.load(d / (split + ".npz")) as data:
                    for k, s in [
                        ("base", "keys"),
                        ("repair", "grounded_keys"),
                        ("rival", "rival_keys"),
                    ]:
                        q, keys = data[k], data[s]
                        assert (
                            np.isfinite(q).all()
                            and np.linalg.norm(q, axis=-1).min() > 1e-8
                        )
                        stamp = time.perf_counter()
                        batches = []
                        for row in layout:
                            render = []
                            for j in range(0, len(q), 32):
                                rec, _ = _route(
                                    m, NAMES, q[j : j + 32], keys[j : j + 32, row]
                                )
                                render.append(rec)
                            batches.append(render)
                        output[k] = dict(
                            names=NAMES,
                            order=layout.tolist(),
                            batches=batches,
                            seconds=time.perf_counter() - stamp,
                        )
                (d / "native" / (split + ".json")).write_text(
                    json.dumps(output, allow_nan=False)
                )
            print(backend, model, tag, round(time.perf_counter() - t, 2), flush=True)
    (root / "native-cost.json").write_text(
        json.dumps(dict(book, total=time.perf_counter() - t))
    )


if __name__ == "__main__":
    folder, backend, q, s = sys.argv[1:]
    for model, path in zip(("qwen", "smol"), (q, s)):
        run(Path(folder), backend, model, path)
