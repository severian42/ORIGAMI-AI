"""Equal development search. No final panel, outputs or external corpus are loaded."""

import sys, time, random, shutil
from pathlib import Path
import numpy as np
from dispatch import events

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "consolidation"))
from cases import protection
from origami.evolve.binding import BindingConfig, _inputs, _schedule, _exact_tokens
from origami.evolve.nexus import _atomic, digest


def examples():
    return dict(
        teach=events("teach", 96),
        dev=events("dev", 15),
        rehearsal=protection("practice", 18),
    )


MODES = ["ce", "binding", "point", "output", "mean", "wrong"]
RATES = [0.00022, 0.00052]


def search(model, out):
    from origami.evolve.binding_mlx import mx, losses, step, diagnose
    from origami.evolve.homeostasis_mlx import Receiver, Bank

    mx.set_cache_limit(640 * 1024**2)
    start = time.monotonic()
    data = examples()
    train, dev, _ = _inputs(**data)
    n = Receiver(model, 6, 8, 469)
    _exact_tokens(n, train[: 96 * 8] + dev)
    t = Bank(n, train)
    d = Bank(n, dev)
    logs = {}
    for mode in MODES:
        logs[mode] = []
        for lr in RATES:
            cfg = BindingConfig(mode=mode, lr=lr, seed=469, steps=96)
            batches = _schedule(cfg, data["teach"], len(data["rehearsal"]) // 2)
            p = n.zero
            n.fold.assign(p)
            state = dict(step=0, moments={})
            curve = []
            b = t.batch(batches[0])
            if mode == "binding":

                def aux(params):
                    n.fold.assign(params)
                    return losses(n, b, cfg.tap, mode)[1]

                val, grad = mx.value_and_grad(aux)(p)
                norms = [
                    sum(mx.sum(g * g).item() for k, g in grad.items() if n.last[k] == j)
                    ** 0.5
                    for j in range(6)
                ]
                print("AUX", val.item(), norms, flush=True)
                assert all(0 < x < 1e6 for x in norms[:3]) and not any(norms[3:])
                n.fold.assign(p)
            before = time.monotonic()
            for j, indices in enumerate(batches, 1):
                if (
                    (out.parent / "STOP").exists()
                    or time.monotonic() - start > 1500
                    or mx.get_active_memory() > 26 * 1024**3
                    or shutil.disk_usage(out.parent).free < 5 * 1024**3
                ):
                    raise TimeoutError("Resource stop")
                p, value = step(n, t.batch(indices), p, state, cfg)
                if j % 32 == 0:
                    n.fold.assign(p)
                    xs, _ = diagnose(n, d, len(data["dev"]), cfg.tap, edits=False)
                    bits = np.array([x["runs"]["native"]["correct"] for x in xs])
                    curve.append([int(bits.all(1).sum()), int(bits.sum())])
            xs, _ = diagnose(n, t, 12, 3, edits=True)
            hits = np.array([x["runs"]["native"]["correct"] for x in xs])
            rec = dict(
                lr=lr,
                curve=curve,
                batches=digest(batches),
                score=[sum(x[i] for x in curve) for i in (0, 1)],
                train=int(hits.sum()),
                seconds=time.monotonic() - before,
            )
            print(mode, lr, curve, rec["train"], round(rec["seconds"], 1), flush=True)
            logs[mode].append(rec)
    best = {k: max(v, key=lambda r: r["score"])["lr"] for k, v in logs.items()}
    print("BEST", best, flush=True)
    _atomic(
        out,
        dict(
            base=n.profile,
            inputs=digest(data),
            trials=logs,
            choice=best,
            seconds=time.monotonic() - start,
            peak=mx.get_peak_memory(),
            work=dict(n.work),
        ),
    )


if __name__ == "__main__":
    search(sys.argv[1], Path(sys.argv[2]))
