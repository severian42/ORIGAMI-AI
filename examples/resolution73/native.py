"""Native attention readouts for the locked comparison, both token assignments."""

import json, sys, time
from pathlib import Path
import numpy as np
from study import TAGS, ARMS, NAMES, layout
from origami import LatentComposer
from origami.evolve.operator71 import _route


def native(m, tag, q, k):
    began = time.perf_counter()
    batches = []
    for order in layout(tag):
        stream = []
        for i in range(0, len(q), 32):
            trace, _ = _route(m, NAMES, q[i : i + 32], k[i : i + 32, order])
            stream.append(trace)
        batches.append(stream)
    return dict(
        seconds=time.perf_counter() - began,
        layout=layout(tag).tolist(),
        names=NAMES,
        batches=batches,
    )


def run(root, be, model, path):
    folder = root / be / model
    start = time.perf_counter()
    with LatentComposer(path, backend=be) as m:
        info = dict(load=time.perf_counter() - start, selection=m.calibrate())
        for tag in TAGS:
            d = folder / tag
            for part in ("dev", "confirm", "protect", "new", "practiced"):
                with np.load(d / (part + ".npz")) as data:
                    stats = {
                        a: native(m, tag, data[a], data[a + "_keys"]) for a in ARMS
                    }
                with (d / (part + "-native.json")).open("x") as f:
                    json.dump(stats, f, allow_nan=False)
            print(be, model, tag, round(time.perf_counter() - start, 2), flush=True)
    (folder / "native-cost.json").write_text(
        json.dumps(dict(info, total=time.perf_counter() - start))
    )


if __name__ == "__main__":
    root, be, q, s = sys.argv[1:]
    if be == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for model, path in zip(("qwen", "smol"), (q, s)):
        run(Path(root), be, model, path)
