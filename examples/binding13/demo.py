"""Local MLX example. No downloads. Give the run a fresh, private output folder."""

from pathlib import Path
import argparse
from origami import BindingConfig, BindingLearner, verify_binding
from dispatch import events


def replay(first):
    return [
        dict(prompt=f"ID: 320\nCopy: 320\nID: {i}\nCopy:", answer=str(i))
        for i in range(first, first + 8)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    a = parser.parse_args()
    teach = events("teach", 12)
    dev = events("dev", 6)
    hold = events("test", 4)
    with BindingLearner(a.model, config=BindingConfig(steps=a.steps)) as learner:
        learner.fit(teach, dev, rehearsal=replay(400), folder=a.folder)
        print("Selected step", verify_binding(a.folder)["picked"])
        screen = learner.screen(a.folder, hold, guards=replay(500))
        print("Complete events before and after", screen["complete"], "of", len(hold))
        print("Guard hits", screen["guards"], "Lost row indices", screen["losses"])
        print("Research screen passed", screen["passed"], "Base restored")
        # Inspect the candidate even if the screen fails. Ordinary generation uses no patch.
        learner.load_candidate(a.folder)
        print("One answer", learner.generate([hold[0]["rows"][0]["prompt"]]))
        records, contrasts = learner.intervene(hold)
        print("Contrast shape", contrasts.shape)
        for k in ("native", "erase", "reverse", "rotate", "transplant", "restore"):
            print(
                k,
                sum(sum(e["runs"][k]["correct"]) for e in records),
                "of",
                len(hold) * 8,
            )
        learner.reset()


if __name__ == "__main__":
    main()
