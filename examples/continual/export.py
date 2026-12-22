"""Repeat one preselected run via the end-user API and export a standalone model."""

from origami.learning import AdaptiveTrainer, Settings, export_update
from origami.benchmark.panel import rows, partition, prepare_panel
from origami.benchmark.data import task_parts, questions
from pathlib import Path
import sys, numpy as np, json

root = prepare_panel(Path(sys.argv[1]), backbone="model")
split = partition(root, 1452)
rec = json.loads(Path("runs/adaptive-0-42.json").read_text())


def example(t, r):
    q, c = task_parts(t, r)
    return dict(prompt=q, choices=c, answer=r["label"])


with AdaptiveTrainer(root / "model", settings=Settings(**rec["settings"])) as trainer:
    for t, ref in zip(rec["order"], rec["history"]):
        data = rows(root, t)
        step = trainer.fit_task(
            t,
            [example(t, data[i]) for i in split[t]["fit"]],
            [example(t, data[i]) for i in split[t]["dev"][:32]],
        )
        print(t, step["selected"], ref["selected"], flush=True)
        assert step["selected"] == ref["selected"]
    trainer.save_report("training.json")
    trainer.save_update("decision.safetensors")
    for t in rec["order"]:
        items = [questions(t, r) for r in rows(root, t, True, blind=True)]
        Path(t + ".json").write_text(json.dumps(items))
export_update(root / "model", "decision.safetensors", "exported")
