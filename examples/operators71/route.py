"""Pass predicted vectors through frozen attention without selecting an answer first."""

import time, sys, json
from pathlib import Path
import numpy as np
from design import read
from origami import LatentComposer
from origami.evolve.operator71 import _route

NAMES = [" Alice", " Bob", " Tom", " Lucy"]
TAGS = ["00", "01", "10", "11", "wic"]


def order(tag):
    side = 2 if tag == "wic" else 4
    rng = np.random.default_rng(71813 + int(tag[0]) if tag != "wic" else 71090)
    a = rng.permutation(side)
    return np.stack((a, np.roll(a, 1)))


def run(folder, backend, model, path):
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    root = folder / model
    dest = root / "native"
    dest.mkdir(exist_ok=False)
    start = time.perf_counter()
    with LatentComposer(path, backend=backend) as m:
        load = time.perf_counter() - start
        t = time.perf_counter()
        cal = m.calibrate()
        book = dict(load=load, selection=cal, calibration=time.perf_counter() - t)
        for tag in TAGS:
            results = {}
            with np.load(root / (tag + "-pred.npz")) as data:
                arms = ["operator", "selected", "pca", "shuffled", "no_interaction"]
                if backend == "hf":
                    arms = arms[:2]
                for k in arms:
                    begin = time.perf_counter()
                    q, keys = data[k], data["keys"]
                    names = NAMES[: keys.shape[1]]
                    layout = order(tag)
                    trace = []
                    states = []
                    for row in layout:
                        batches = []
                        for i in range(0, len(q), 32):
                            rec, h = _route(
                                m, names, q[i : i + 32], keys[i : i + 32, row]
                            )
                            batches.append(rec)
                            if k == "operator":
                                states.append(h)
                        trace.append(batches)
                    results[k] = dict(
                        seconds=time.perf_counter() - begin,
                        names=names,
                        order=layout.tolist(),
                        batches=trace,
                    )
                    if states:
                        np.save(dest / (tag + "-hidden.npy"), np.vstack(states))
            (dest / (tag + ".json")).write_text(json.dumps(results, allow_nan=False))
            print(backend, model, tag, "done", flush=True)
    (dest / "cost.json").write_text(
        json.dumps(dict(book, total=time.perf_counter() - start))
    )


if __name__ == "__main__":
    folder, backend, qwen, smol = sys.argv[1:]
    for model, path in zip(("qwen", "smol"), (qwen, smol)):
        run(Path(folder), backend, model, path)
