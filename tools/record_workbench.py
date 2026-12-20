"""Rebuild only the shipped examples using installed local checkpoints."""

from pathlib import Path
import json
from origami import autonomous
from origami.workbench.recipes import MODELS, EXAMPLES, run


def pack(results):
    for runs in results.values():
        for trial in runs.values():
            for answer in trial.get("answers", {}).values():
                answer["work"] = trial["work"]
    return (
        json.dumps(results, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


if __name__ == "__main__":
    import sys

    results = {}
    for model in MODELS:
        with autonomous(model) as bot:
            results[model] = {
                name: run(bot, inputs) for name, inputs in EXAMPLES.items()
            }
    with Path(sys.argv[1]).open("x") as out:
        out.write(pack(results))
