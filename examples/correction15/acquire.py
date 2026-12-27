"""Calibration only. Generate full first lines at a frozen panel of interventions."""

from pathlib import Path
from time import monotonic
import sys, shutil
import numpy as np
from origami.evolve.correction import (
    CorrectionPolicy,
    _validate_events,
    BindingConfig,
    BindingLearner,
    verify_binding,
    parse_record,
)
from origami.evolve.correction_mlx import batches, Tap, mx
from origami.evolve.nexus import digest, _atomic, _read
from tasks15 import events, rows


def opened(model, folder):
    cfg = BindingConfig(**verify_binding(folder)["config"])
    return BindingLearner(model, config=cfg).load_candidate(folder)


def guard(path, then):
    if (
        (path / "STOP").exists()
        or monotonic() - then > 1800
        or shutil.disk_usage(path).free < 5 * 2**30
        or mx.get_active_memory() > 24 * 2**30
    ):
        raise RuntimeError("Local budget reached")


def run(root, model, folder, quick=False):
    start = monotonic()
    root = Path(root)
    folder = Path(folder)
    out = root / folder.name
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    mx.set_cache_limit(640 * 2**20)
    with opened(model, folder) as runner:
        n = runner.n
        key = n.fold.identifier()
        print("loaded", folder.name, round(monotonic() - start, 2), key, flush=True)
        fit = events("fit")[: 4 if quick else None]
        dev = events("dev")[: 3 if quick else None]
        # Calibration inputs may repeat relation families but must be fresh prompts.
        flags = set()
        for split, ev in (("fit", fit), ("dev", dev)):
            prompts, y = _validate_events(ev)
            assert not (flags & set(prompts))
            flags.update(prompts)
            flat = rows(ev)
            features = np.zeros((len(y), 40))
            actions = [0, -12, 12] if quick else [0, -18, 18, -9, 9]
            raw = {str(k): [None] * len(y) for k in actions}
            loop = monotonic()
            reference = (
                [runner.generate([p], tokens=6)[0] for p in prompts] if quick else None
            )
            counts = dict(prefix=0, tail=0, decode=0)
            for j, batch in enumerate(batches(n, prompts)):
                if j and j % 128 == 0:
                    print(
                        "progress",
                        folder.name,
                        split,
                        j,
                        round(monotonic() - loop, 1),
                        flush=True,
                    )
                guard(root, start)
                t = Tap(n, batch)
                features[t.idx] = t.x
                for k in actions:
                    z = t.finish(
                        t.branch(
                            np.full(len(batch), k), check=(k == 0 and (quick or j == 0))
                        )
                    )
                    for idx, r in zip(t.idx, z, strict=True):
                        raw[str(k)][idx] = r
                if quick:
                    assert t.finish(t.branch(np.zeros(len(batch)))) == [
                        raw["0"][i] for i in t.idx
                    ]
                    assert all(raw["0"][i]["text"] == reference[i] for i in t.idx)
                counts["prefix"] += t.work
                counts["tail"] += t.tail_count
                counts["decode"] += t.decode_count
            if split == "fit":
                policy = CorrectionPolicy(
                    key, features, y, [digest(p) for p in prompts]
                )
                policy.save(out / "pilot-only.json")
                assert (
                    CorrectionPolicy.load(out / "pilot-only.json")._record
                    == policy._record
                )
            assert key == n.fold.identifier()
            rec = dict(
                state=key,
                split=split,
                rows=flat,
                y=y.tolist(),
                x=features.tolist(),
                arms=raw,
                counts=counts,
                seconds=monotonic() - loop,
                peak=mx.get_peak_memory(),
            )
            _atomic(out / (split + ".json"), rec)

            def hits(k):
                return sum(x["text"] == r["answer"] for x, r in zip(raw[str(k)], flat))

            plus = sum(
                raw[str(max(actions) * int(y[i]))][i]["text"] == r["answer"]
                for i, r in enumerate(flat)
            )
            neg = sum(
                raw[str(-max(actions) * int(y[i]))][i]["text"] == r["answer"]
                for i, r in enumerate(flat)
            )
            print(
                folder.name,
                split,
                len(y),
                [hits(k) for k in actions],
                plus,
                neg,
                round(rec["seconds"], 1),
                flush=True,
            )
            if quick:
                assert plus > neg and plus > hits(0)
    print("total", monotonic() - start, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:4], quick=len(sys.argv) > 4)
