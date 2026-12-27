"""Offline live audit. All training histories must already be complete."""

from pathlib import Path
import argparse, sys, time
from origami import InvariantLearner
from origami.evolve.consolidation import _diagnose, _flatten
from origami.evolve.nexus import _atomic, _read, digest
from train_study import design, locked, inputs
from cases import families

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "homeostasis"))
from evaluate import panels, protect, controls, live


def testing(data):
    groups = {}
    for key, n in (("test", 24), ("hotel", 16)):
        for familiar in (True, False):
            groups[key + ("-known" if familiar else "-new")] = families(
                key, n, familiar=familiar
            )
    return dict(
        groups=groups,
        previous=panels(data, "audit"),
        questions=protect(data, test=True),
    )


def run(model, path, root, data):
    from origami.evolve.homeostasis_mlx import Bank, metrics, mx

    start = time.monotonic()
    mx.set_cache_limit(672 * 1024**2)
    lock = locked(root)
    panel = testing(data)
    dest = root / "audit" / model
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    earlier = dest / "inputs.json"
    if earlier.exists():
        if _read(earlier) != dict(panel=panel, lock=lock):
            raise ValueError("Changed evaluation")
    else:
        _atomic(earlier, dict(panel=panel, lock=lock))
    qid = digest(panel)
    # All models see precisely the same order. Keep raw answers separate from development.
    joined = sum(panel["groups"].values(), [])
    rows = _flatten(joined, seen_keys=set(), seen_text=set())
    run = None
    bank = None
    original = None
    jobs = [(k, c) for k, m, _, c in design() if m == model]
    try:
        for key, cfg in [(model + "-base", jobs[0][1])] + jobs:
            if (root / "STOP").exists():
                raise TimeoutError("Study paused")
            if run is None or cfg.seed != run.config.seed:
                if run is not None:
                    run.close()
                    bank = None
                run = InvariantLearner(path, config=cfg)
                if (
                    run.n.profile
                    != _read(root / jobs[0][0] / "run.json")["spec"]["base"]
                ):
                    raise ValueError("Wrong base")
            run.config = cfg
            f = dest / (key + ".json")
            if key != model + "-base":
                run.load(root / key)
            state = run.n.fold.identifier()
            if f.exists():
                rec = _read(f)
                if (rec["lock"], rec["panel"], rec["weights"]) != (lock, qid, state):
                    raise ValueError("Changed evaluation binding")
            else:
                t = time.monotonic()
                count = run.n.work.copy()
                measured = run.audit(joined)
                prior = live(run.n, panel["previous"])
                qa = controls(run.n, panel["questions"])
                if bank is None:
                    bank = Bank(run.n, rows)
                diag = metrics(
                    run.n, bank, run.n.fold.params, list(range(len(rows) // 2))
                )
                rec = dict(
                    lock=lock,
                    panel=qid,
                    base=run.n.profile,
                    weights=state,
                    families=measured,
                    old=prior,
                    qa=qa,
                    diagnostic=diag,
                    diagnosis=_diagnose(diag, len(joined)),
                    seconds=time.monotonic() - t,
                    work=dict(run.n.work - count),
                    peak=mx.get_peak_memory(),
                )
                _atomic(f, rec)
            z = rec["families"]["report"]
            print(
                key,
                z["complete"],
                z["pairs"],
                z["exact"],
                rec["qa"]["correct"],
                round(rec["seconds"], 1),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        if run is not None:
            run.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["smol", "qwen"])
    p.add_argument("path", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    run(a.model, a.path, a.root, a.data)
