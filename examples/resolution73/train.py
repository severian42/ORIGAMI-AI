"""Fit the frozen-backbone maps. No test answer files are read."""

from pathlib import Path
import time, json, sys
import numpy as np
from data import read
from origami import LatentComposer, RelationalOperator
from origami.evolve.attention70 import features

ROLES = ("left", "right", "outcome")


def run(root, backend, model, path):
    dest = root / "maps" / backend / model
    dest.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    with LatentComposer(path, backend=backend) as m:
        cost = {"load": time.monotonic() - start, "calibration": m.calibrate()}
        for panel in "01":
            src = root / "data" / panel
            d = dest / panel
            d.mkdir()
            clock = time.monotonic()
            for role, classes in read(src / "skill.json").items():
                pairs = [(g[i], g[i + 1]) for g in classes for i in range(0, len(g), 2)]
                independent = set(pairs)
                name = panel + role
                cost[name] = m.fit(
                    name, pairs, verify=lambda a, b: (a, b) in independent
                )
                m.save_skill(name, d / (role + ".safetensors"))
            cost[panel + "-skills"] = time.monotonic() - clock
            for world in "01":
                clock = time.monotonic()
                op = RelationalOperator(m, *[panel + r for r in ROLES])
                triples = read(src / (world + "-observed.json"))
                observed = set(map(tuple, triples))
                cost[panel + world] = op.fit(
                    triples,
                    verify=lambda *t: t in observed,
                    rank=3,
                    ridge=0.08 if model == "qwen" else 1.0,
                    shrink=0.015,
                    refine=3,
                )
                op.save(d / (world + ".safetensors"))
                cost[panel + world + "-fit"] = time.monotonic() - clock
            for part in ["train", "dev", "confirm", "protect", "new", "practiced"]:
                clock = time.monotonic()
                arrays = {}
                for role, groups in read(src / (part + ".json")).items():
                    if part != "train":
                        groups = groups[:16]
                    ids = m._inputs(sum(groups, []), set())
                    value = features(m._n, ids)
                    assert len(ids) == len(value) and np.isfinite(value).all()
                    arrays[role] = value.reshape(len(groups), len(groups[0]), -1)
                cost[panel + "-" + part] = time.monotonic() - clock
                np.savez(d / (part + ".npz"), **arrays)
            print(model, backend, panel, round(time.monotonic() - start, 2), flush=True)
    (dest / "cost.json").write_text(
        json.dumps(dict(cost, total=time.monotonic() - start))
    )


if __name__ == "__main__":
    root, be, q, s = sys.argv[1:]
    if be == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for name, path in zip(("qwen", "smol"), (q, s)):
        run(Path(root), be, name, path)
