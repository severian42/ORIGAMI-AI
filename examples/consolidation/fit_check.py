"""Secondary in-sample diagnostic. Never calls this a held-out audit."""

from pathlib import Path
import argparse
from train_study import design, inputs, locked
from origami import InvariantLearner
from origami.evolve.consolidation import _flatten, _diagnose
from origami.evolve.nexus import _read, _atomic
import time


def estimate(model, base, root):
    from origami.evolve.homeostasis_mlx import Bank, metrics, mx

    mx.set_cache_limit(672 * 1024**2)
    lock = locked(root)
    groups = inputs()["teach"]
    rows = _flatten(groups, seen_keys=set(), seen_text=set())
    names = [(k, c) for k, m, _, c in design() if m == model]
    out = root / "in-sample"
    out.mkdir(exist_ok=True, mode=0o700)
    start = time.monotonic()
    learner = None
    try:
        for name, cfg in [(model + "-base", names[0][1]), *names]:
            if (root / "STOP").exists():
                raise TimeoutError("Diagnostic paused")
            if learner is None or learner.config.seed != cfg.seed:
                if learner is not None:
                    learner.close()
                    bank = None
                learner = InvariantLearner(base, config=cfg)
                bank = Bank(learner.n, rows)
            learner.config = cfg
            if name != model + "-base":
                learner.load(root / name)
            trace = metrics(
                learner.n, bank, learner.n.fold.params, list(range(len(rows) // 2))
            )
            s = _diagnose(trace, len(groups))
            _atomic(
                out / (name + ".json"),
                dict(
                    lock=lock,
                    in_sample=True,
                    weights=learner.n.fold.identifier(),
                    trace=trace,
                    summary=s,
                    elapsed=time.monotonic() - start,
                ),
            )
            print(
                name,
                s["complete"],
                s["pairs"],
                s["exact"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        if learner is not None:
            learner.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["smol", "qwen"])
    p.add_argument("path", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    estimate(a.model, a.path, a.root)
