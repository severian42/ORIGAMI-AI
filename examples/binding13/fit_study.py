"""Train all paths before running challenge.py. Use a private root on local storage."""

from dataclasses import asdict
from pathlib import Path
import time, sys
from origami.evolve.binding import BindingConfig, BindingLearner, verify_binding
from origami.evolve.nexus import _read, digest
from rates import examples, MODES, RATES


def paths(root, key):
    tune = _read(root / "dev" / (key + ".json"))
    if (
        tune["inputs"] != digest(examples())
        or len({r["batches"] for trials in tune["trials"].values() for r in trials})
        != 1
    ):
        raise ValueError("Tuning disagreement")
    for i, seed in enumerate((313, 1979)):
        order = MODES if (key == "qwen") != bool(i) else MODES[::-1]
        for mode in order:
            trials = tune["trials"][mode]
            rate = max(trials, key=lambda x: x["score"])["lr"]
            if [x["lr"] for x in trials] != RATES or rate != tune["choice"][mode]:
                raise ValueError("Selection disagreement")
            yield f"{key}-{seed}-{mode}", BindingConfig(
                mode=mode, seed=seed, steps=256, lr=rate
            )


def locked(root):
    history = {}
    for key in ("smol", "qwen"):
        costs = {}
        for name, cfg in paths(root, key):
            folder = root / name
            spec = verify_binding(folder)
            rec = _read(folder / "run.json")
            study = rec["study"]
            if (
                spec["base"] != _read(root / "dev" / (key + ".json"))["base"]
                or spec["data"] != digest(examples())
                or spec["config"] != asdict(cfg)
            ):
                raise ValueError("Changed design")
            mark = digest(
                [spec["initial"], spec["parameters"], study["schedule"], study["work"]]
            )
            if costs.setdefault(cfg.seed, mark) != mark:
                raise ValueError("Unequal exposures or work")
            history[name] = digest(rec)
    return digest(history)


def run(root, key, model):
    import mlx.core as mx

    mx.set_cache_limit(640 * 1024**2)
    start = time.monotonic()
    data = examples()
    obj = None
    try:
        for name, cfg in paths(root, key):
            if (root / "STOP").exists() or time.monotonic() - start > 2400:
                raise TimeoutError("Study stop")
            folder = root / name
            if (folder / "run.json").exists():
                verify_binding(folder)
                continue
            if obj is None or cfg.seed != obj.config.seed:
                if obj:
                    obj.close()
                obj = BindingLearner(model, config=cfg)
            obj.config = cfg
            if obj.n.profile != _read(root / "dev" / (key + ".json"))["base"]:
                raise ValueError("Model changed")
            spec = obj.fit(**data, folder=folder, seconds=480)
            assert obj.n.fold.identifier() == spec["initial"]
            obj.load_candidate(folder)
            assert obj.n.fold.identifier() == spec["candidate"]
            obj.reset()
            rec = _read(folder / "run.json")
            print(
                name,
                spec["picked"],
                [(r["complete"], r["exact"]) for r in rec["study"]["history"]],
                round(spec["norm"], 4),
                round(rec["seconds"], 1),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        if obj:
            obj.close()


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(locked(Path(sys.argv[1])))
    else:
        run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
