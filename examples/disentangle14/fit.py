"""CPU replay and sequential Apple MLX training. Does not construct challenge inputs."""

import sys, time, shutil
from pathlib import Path
from dataclasses import asdict
from records import teaching
from origami.evolve.disentangle import OrderLearner, MODES, _pack
from origami.evolve.binding import verify_binding
from origami.evolve.nexus import digest, _read, _atomic

SEEDS = (829, 1553)
RATES = (0.00028, 0.00056)


def design(key, tune):
    for seed in (943,) if tune else SEEDS:
        forward = (seed != 1553) == (key == "qwen")
        for mode in MODES if forward else MODES[::-1]:
            if tune:
                for j, rate in enumerate(RATES):
                    yield f"{key}-{mode}-{j}", OrderLearner.config(
                        mode, seed=seed, steps=64, lr=rate
                    )
            else:
                yield f"{key}-{seed}-{mode}", OrderLearner.config(
                    mode, seed=seed, steps=224, lr=choice(key, mode)
                )


def choice(key, mode):
    return RATES[SELECTED[key][mode]]


SELECTED = {}


def pick(root):
    # First reward complete eight-row tables for both receivers, then exact responses.
    selections = {}
    for model in ("qwen", "smol"):
        selections[model] = {}
        matches = set()
        for mode in MODES:
            scores = []
            for j, lr in enumerate(RATES):
                run = root / "tune" / f"{model}-{mode}-{j}"
                record = _read(run / "run.json")
                if record["spec"]["config"] != asdict(
                    OrderLearner.config(mode, seed=943, steps=64, lr=lr)
                ):
                    raise ValueError("Development configuration changed")
                trial = record["study"]
                matches.add(
                    digest(
                        [
                            trial["schedule"],
                            trial["work"],
                            record["spec"]["initial"],
                            record["spec"]["data"],
                        ]
                    )
                )
                scores.append(
                    tuple(
                        sum(r[k] for r in trial["history"])
                        for k in ("complete", "exact")
                    )
                )
            selections[model][mode] = max(range(2), key=scores.__getitem__)
        if len(matches) != 1:
            raise ValueError("Unequal development search")
    SELECTED.update(selections)
    return selections


def seal(root):
    pick(root)
    data = teaching()
    mark = digest(
        dict(
            teach=_pack(data["teach"]),
            dev=_pack(data["dev"]),
            rehearsal=data["rehearsal"],
        )
    )
    checks = {}
    for key in ("smol", "qwen"):
        profiles = set()
        paired = {}
        for tune in (True, False):
            for name, cfg in design(key, tune):
                run = (root / "tune" if tune else root) / name
                rec = _read(run / "run.json")
                spec = verify_binding(run)
                profiles.add(spec["base"])
                if spec["config"] != asdict(cfg) or spec["data"] != mark:
                    raise ValueError("Unmatched inputs")
                code = digest(
                    [
                        spec["initial"],
                        spec["parameters"],
                        rec["study"]["schedule"],
                        rec["study"]["work"],
                    ]
                )
                if paired.setdefault(cfg.seed, code) != code:
                    raise ValueError("Unequal exposures")
                checks[name] = digest(rec)
        if len(profiles) != 1:
            raise ValueError("Model changed")
    return digest(checks)


def run(root, key, path, tune):
    import mlx.core as mx

    mx.set_cache_limit(640 * 1024**2)
    started = time.monotonic()
    if not tune:
        print("Development", pick(root), flush=True)
    out = root / "tune" if tune else root
    data = teaching()
    obj = None
    try:
        for name, cfg in design(key, tune):
            if (root / "STOP").exists() or time.monotonic() - started > 2400:
                raise TimeoutError("Stopped")
            folder = out / name
            if (folder / "run.json").exists():
                verify_binding(folder)
                continue
            if obj is None or cfg.seed != obj.engine.config.seed:
                if obj:
                    obj.close()
                obj = OrderLearner(path, seed=cfg.seed)
            obj.engine.config = cfg
            meta = obj.fit(**data, folder=folder, seconds=480)
            n = obj.engine.n
            if (
                n.fold.identifier() != meta["initial"]
                or obj.load_candidate(folder).engine.n.fold.identifier()
                != meta["candidate"]
            ):
                raise ValueError("Reload mismatch")
            obj.reset()
            rec = _read(folder / "run.json")
            print(
                name,
                cfg.lr,
                meta["picked"],
                [(h["complete"], h["exact"]) for h in rec["study"]["history"]],
                round(rec["seconds"], 1),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    finally:
        if obj:
            obj.close()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        print(seal(root))
    else:
        run(root, sys.argv[2], sys.argv[3], sys.argv[4] == "tune")
