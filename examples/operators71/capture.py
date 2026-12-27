"""Cache independent frozen encodings. Does not read the policy book or WiC test labels."""

import json, time, sys
from pathlib import Path
import numpy as np
from origami import LatentComposer
from origami.evolve.attention70 import features


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def capture(m, panels, path, stage):
    path.mkdir(parents=True, exist_ok=True)
    stats = {}

    def fit(name, pairs):
        start = time.monotonic()
        dest = path / (name + ".safetensors")
        if stage == "test":
            tag = m.load_skill(name, dest)
            stats[name] = dict(load=time.monotonic() - start, digest=tag)
        else:
            accepted = set(map(tuple, pairs))
            record = m.fit(name, pairs, verify=lambda a, b: (a, b) in accepted)
            record["digest"] = m.save_skill(name, dest)
            stats[name] = dict(record, elapsed=time.monotonic() - start)

    def collect(name, split, texts):
        t = time.monotonic()
        ids = []
        for j in range(0, len(texts), 512):
            ids.extend(m._inputs(texts[j : j + 512]))
        raw = features(m._n, ids)
        seconds = time.monotonic() - t
        z = m._skills[name].project(raw)
        stats[name + "_" + split] = dict(
            encoding=seconds,
            total=time.monotonic() - t,
            positions=sum(
                len(a) * max(map(len, a))
                for a in [ids[j : j + 16] for j in range(0, len(ids), 16)]
            ),
            count=len(ids),
        )
        np.savez(path / (name + "_" + split + ".npz"), z=z, raw=raw)

    parts = ["train", "dev"] if stage == "develop" else ["test"]
    for panel in ["0", "1"]:
        for field, series in read(panels, panel + "skill").items():
            pairs = [[v[i], v[i + 1]] for v in series for i in range(0, len(v), 2)]
            name = panel + field
            fit(name, pairs)
            for split in parts:
                collect(
                    name,
                    split,
                    [t for v in read(panels, panel + split)[field] for t in v],
                )
            print(path.name, name, flush=True)
    fit("wic", read(panels, "wicskill"))
    for split in parts:
        texts = read(panels, "wic" + split)
        collect("wic", split, [t for row in texts for t in row[:2]])
        print(path.name, "wic", split, flush=True)
    (path / (stage + "-cost.json")).write_text(
        json.dumps(stats, indent=2, allow_nan=False)
    )


def run(stage, backend, root, dest, *models):
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    assert stage in ["develop", "test"] and len(models) == 2
    for model, tag in zip(models, ("qwen", "smol")):
        folder = Path(dest) / tag
        file = folder / (stage + "-meta.json")
        if file.exists():
            raise FileExistsError(file)
        t = time.monotonic()
        with LatentComposer(model, backend=backend) as m:
            start = time.monotonic()
            sel = m.calibrate()
            if sel["action"] != "ready":
                raise RuntimeError("Calibration failed")
            info = dict(
                backend=backend,
                load=start - t,
                selection=sel,
                calibrate=time.monotonic() - start,
            )
            capture(m, Path(root), folder, stage)
        file.write_text(json.dumps(dict(info, total=time.monotonic() - t), indent=2))
        print(tag, "done", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
