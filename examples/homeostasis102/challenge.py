"""Offline negative controls for the recorded strict Qwen run. Reads no outside answer key."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

from panels import load, ALL
from run import compare
from origami.evolve.job import _key
from origami.unified.qualification import verify_decisions


def edits(r):
    cycle = r["homeostasis"]
    trial = cycle["segments"][0]
    block = next(iter(trial["blocks"]))
    # Each edit is independently applied to a fresh copy of the same report.
    return [
        ("sign forecast", trial["confusion"], "tp", trial["confusion"]["tp"] + 1),
        ("half step", trial["half"]["calls"], 0, trial["half"]["calls"][0] + 3),
        ("support", cycle["support"]["calls"], 0, 1.4),
        ("anchor", trial, "rate", 0.0),
        ("restored state", trial, "final_id", "a" * 64),
        ("memory verdict", cycle["memory"]["decision"], "passed", False),
        ("segment count", cycle, "segments", cycle["segments"][:-1]),
        (
            "batch order",
            r["trace"]["rounds"][1]["steps"][0],
            "batch",
            list(reversed(r["trace"]["rounds"][1]["steps"][0]["batch"])),
        ),
        ("alarm", trial, "alarm", False),
        ("baseline", trial["options"]["revert"]["calls"], 1, 100),
        (
            "drift",
            trial["blocks"][block],
            "after",
            trial["blocks"][block]["before"] + 1,
        ),
        (
            "coverage",
            trial,
            "options",
            {k: v for k, v in trial["options"].items() if k != "restore." + block},
        ),
        ("guard", r["guard"]["copy"], 0, "wrong"),
        ("loss", r["trace"]["rounds"][0]["steps"][0]["guidance"]["floor"], 0, 99),
        ("transfer", r["transfer"]["scores"]["calls"], "lost", 999),
        ("event", cycle, "events", cycle["events"][:-1]),
        ("claim", r, "passed", True),
        ("memory output", r["memory_before"]["calls"], 0, "wrong"),
        ("budget", r["total_work"], "updates", 37),
    ]


def challenge(root):
    row = load(root / "full/record.json")
    data = load(root / "prompts.json")
    data.pop("observe")
    replay = partial(
        verify_decisions,
        **data,
        checkers={k: partial(compare, k) for k in ALL},
        version="course-1",
    )
    r = row["result"]
    if (
        replay(r, sha256=row["hash"])
        or r["homeostasis"]["segments"][0]["choice"] != "revert"
    ):
        raise ValueError("Expected the original strict rollback case")
    for i in range(len(edits(r))):
        modified = deepcopy(r)
        name, obj, key, value = edits(modified)[i]
        if obj[key] == value:
            raise ValueError("Unexpected starting value for " + name)
        obj[key] = value
        # Bypass the ordinary digest check to exercise decision consistency.
        try:
            replay(modified, sha256=_key(modified))
        except ValueError as exc:
            print(name, exc)
        else:
            raise RuntimeError("Accepted altered " + name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    challenge(p.parse_args().root)
