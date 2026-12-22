"""Build a Workbench trace from an existing run. No prompts or example IDs included."""

from origami.learning.trainer import audit_skill, report, Settings
from origami.benchmark.panel import rows
from pathlib import Path
import sys, numpy as np, json

root = Path(sys.argv[1])
rec = json.loads(Path("runs/adaptive-0-42.json").read_text())
work = json.loads(Path("records/work.json").read_text())
work.pop("max_error", None)
data = report(Settings(**rec["settings"]), rec["history"], work)
data["audit"] = {}
with np.load("runs/adaptive-0-42.npz") as pred:
    for stage, t in enumerate(rec["order"], 1):
        r = rows(root, t, True)
        assert np.array_equal(
            [x["idx"] for x in r], np.load(f"records/{t}-validation.npz")["ids"]
        )
        y = 1.0 - 2 * np.array([x["label"] for x in r])
        data["audit"][t] = audit_skill(pred[t], y, stage)
with Path("replay.json").open("x") as f:
    json.dump(data, f, allow_nan=False, indent=1)
