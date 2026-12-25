"""Create a gated Evolve lesson from the composition study. No model required."""

import argparse
from pathlib import Path
from origami import RSI
from origami.evolve import save_lesson, starter
from prepare import V, load, prompt


def build(data, arch, *, paths=True):
    def item(r):
        return dict(prompt=prompt(r["text"], arch), answer=r["answer"], pair=r["pair"])

    rows = [
        dict(item(r), stage=r["stage"], **({"path": list(r["path"])} if paths else {}))
        for r in load(data, "train")
    ]
    dev = [item(r) for r in load(data, "dev")]
    # Borrow the small illustrative protection panels, never the incident task.
    lesson = starter()
    lesson.update(
        discover=dev[:16],
        calibration=dev[16:32],
        scaffold="",
        settings=dict(
            steps=48,
            rounds=1,
            lr=0.0004,
            seed=89,
            tokens=6,
            stop="eos",
            depth=2,
            rank=8,
            batch=16,
        ),
    )
    lesson["validation"]["target"] = dev[32:]
    lesson["test"]["target"] = [
        item(r) for p in ("held", "long") for r in load(data, p)
    ]
    return RSI.curriculum(lesson, rows=rows, coordinates=V)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", required=True, choices=["s3", "q3"])
    p.add_argument(
        "--endpoints", action="store_true", help="Teach the direction without distance"
    )
    a = p.parse_args()
    task = build(a.data, a.arch, paths=not a.endpoints)
    save_lesson(task.lesson(), a.out)
    print("Lesson saved. Replace the illustrative guards before deploying.")
