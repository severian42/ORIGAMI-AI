"""Local NEXUS 1.2 experimental design. No held-out data path enters fit."""

from pathlib import Path
from dataclasses import asdict
import time, argparse
from origami import InvariantLearner, ConsolidationConfig, verify_consolidation
from origami.evolve.nexus import _atomic, _read, digest
from cases import families, protection

ARMS = {
    "adaptive": ("family", "weakest", "invariant"),
    "standard": ("ce", "uniform", "accuracy"),
    "uniform": ("family", "uniform", "invariant"),
    "pointwise": ("ce", "weakest", "invariant"),
    "mean": ("family", "weakest", "accuracy"),
    "shuffled": ("shuffled", "weakest", "invariant"),
}


def design():
    for model, seed in [("smol", 1103), ("smol", 2017), ("qwen", 1103)]:
        names = list(ARMS) if seed == 1103 else ["standard", "adaptive"]
        if model == "qwen":
            names.reverse()
        for arm in names:
            objective, focus, gate = ARMS[arm]
            cfg = ConsolidationConfig(
                rounds=4,
                steps=64,
                seed=seed,
                lr=rate(model, arm),
                objective=objective,
                focus=focus,
                gate=gate,
            )
            yield f"{model}-{seed}-{arm}", model, arm, cfg


def rate(model, arm):
    if model == "smol":
        return 0.00048 if arm == "standard" else 0.00024
    return 0.00048


def inputs():
    return dict(
        teach=families("teach", 64),
        dev=families("dev", 12),
        confirm=families("confirm", 8),
        rehearsal=protection("practice", 18),
        guards=protection("protect", 6),
    )


def train(model, path, root):
    import mlx.core as mx

    mx.set_cache_limit(672 * 1024**2)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = inputs()
    start = time.monotonic()
    learner = None
    try:
        for key, family, arm, cfg in design():
            if model != family:
                continue
            if (root / "STOP").exists():
                raise TimeoutError("Study paused between arms")
            if learner is None or learner.config.seed != cfg.seed:
                if learner is not None:
                    learner.close()
                learner = InvariantLearner(path, config=cfg)
                print(
                    family,
                    cfg.seed,
                    learner.n.profile,
                    learner.n.fold.count,
                    flush=True,
                )
            learner.config = cfg
            folder = root / key
            before = learner.n.work.copy()
            t = time.monotonic()
            report = learner.fit(**data, folder=folder, seconds=1800)
            seconds = time.monotonic() - t
            lock = root / (key + ".json")
            run = _read(folder / "run.json")
            if lock.exists():
                if _read(lock)["history"] != digest(run):
                    raise ValueError("Training history changed")
            else:
                _atomic(
                    lock,
                    dict(
                        history=digest(run),
                        config=asdict(cfg),
                        report=report,
                        seconds=seconds,
                        work=dict(learner.n.work - before),
                        peak=mx.get_peak_memory(),
                    ),
                )
            v = report["confirmation"]
            print(
                key,
                [(x["focus"], x["choice"]) for x in report["history"]],
                v["exact"],
                v["pairs"],
                v["complete"],
                round(seconds, 1),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        if learner is not None:
            learner.close()


def locked(root):
    out = {}
    draws = {}
    for key, model, arm, cfg in design():
        lock = _read(root / (key + ".json"))
        run = _read(root / key / "run.json")
        if (
            not lock["report"]["complete"]
            or verify_consolidation(root / key) != lock["report"]
            or digest(run) != lock["history"]
            or lock["config"] != asdict(cfg)
            or run["spec"]["config"] != asdict(cfg)
        ):
            raise ValueError("Incomplete or changed training run")
        for step in range(1, cfg.rounds + 1):
            event = _read(root / key / f"round-{step:03d}" / "decision.json")
            groups = [
                [x if j not in (14, 15) else x // 7 for j, x in enumerate(batch)]
                for batch in event["batches"]
            ]
            if draws.setdefault((cfg.seed, step), groups) != groups:
                raise ValueError("Unmatched exposures")
        out[key] = lock["history"]
    return digest(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["smol", "qwen"])
    p.add_argument("path", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    train(a.model, a.path, a.root)
