"""Post-hoc guard-only control at the guarded baseline's regularization."""

import json, numpy as np, sys
from pathlib import Path
from study import orders, seeds, frames, tensors, fit, write, data
from origami.benchmark.panel import rows, prepare_panel

panel = prepare_panel(
    Path(sys.argv[1]), backbone="small" if "--small" in sys.argv else "model"
)
lock = json.loads(Path("lock.json").read_text())
val = data("validation")
for t, d in val.items():
    r = rows(panel, t, True)
    assert np.array_equal(d["ids"], [x["idx"] for x in r])
    d["y"] = np.array([x["label"] for x in r])
ev = frames(val)
xe = tensors(val, slice(None))
for i, order in enumerate(orders):
    for seed in seeds:
        rec, pred, state = fit(
            "unguarded", lock["chosen"]["sequential"]["param"], order, seed, ev, xe
        )
        base = Path("runs") / f"open-{i}-{seed}"
        write(str(base) + ".json", rec)
        np.savez(str(base) + ".npz", **pred, a=np.stack(state))
