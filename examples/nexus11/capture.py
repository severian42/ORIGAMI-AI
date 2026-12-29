"""Collect a label-blind observation bank, safely resuming a partial capture."""

import argparse, hashlib, json, os, time, sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
from origami.nexus.model import observe, identify, file_hash, Limits


def collect(model, root, out, backend):
    out.mkdir(exist_ok=True)
    path = out / "features.npz"
    raw = root / "bank.json"
    bank = file_hash(raw)
    if bank != json.loads((root / "inputs.lock").read_text())[raw.name]:
        raise ValueError("Changed input")
    start = time.monotonic()
    packages = {}
    for k in ("numpy", "torch", "mlx", "mlx-lm", "tokenizers", "transformers"):
        try:
            packages[k] = version(k)
        except PackageNotFoundError:
            pass
    identity = identify(model)
    code = [
        file_hash(Path(sys.modules[observe.__module__].__file__).parent / q)
        for q in ("inkling.py", "model.py")
    ]
    info = dict(
        model=identity, backend=backend, bank=bank, code=code, versions=packages
    )
    items = sorted(
        (hashlib.sha256(p.encode()).hexdigest(), p) for p in json.loads(raw.read_text())
    )
    keys, x, s, other, runs = [], [], [], [], []
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            if info != json.loads(d["info"].item()):
                raise ValueError("Incompatible run")
            keys, x, s, other = map(list, (d["keys"], d["x"], d["s"], d["other"]))
            runs = json.loads(d["runs"].item())
            if list(keys) != [k for k, p in items[: len(x)]]:
                raise ValueError("Changed prompt order")
    if len(keys) == len(items):
        return
    with observe(
        model,
        limits=Limits(memory_gib=22, reserve_gib=8, swap_growth_gib=0.75),
        folder=out,
        backend=backend,
    ) as net:
        for key, p in items[len(keys) :]:
            h, z, a = net(p)
            keys.append(key)
            x.append(h)
            s.append(z)
            other.append(a)
            if len(keys) % 32 == 0 or len(keys) == len(items):
                stats = dict(**net.stats(), wall=time.monotonic() - start)
                print(len(keys), stats, flush=True)
                with (out / "capture.tmp").open("wb") as f:
                    np.savez(
                        f,
                        keys=keys,
                        x=x,
                        s=s,
                        other=other,
                        info=json.dumps(info),
                        runs=json.dumps(runs + [stats]),
                    )
                os.replace(out / "capture.tmp", path)
    if identify(model) != identity:
        raise ValueError("Checkpoint changed")
    print("Completed", file_hash(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    a = p.parse_args()
    collect(a.model, a.root, a.out, a.backend)
