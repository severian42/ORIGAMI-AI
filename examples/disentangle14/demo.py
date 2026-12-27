"""Run on two complementary tasks using one working adapter and a local MLX model."""

import argparse
from pathlib import Path
from origami import OrderLearner, verify_binding
from records import panel, rehearsal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    a = parser.parse_args()
    with OrderLearner(a.model, steps=a.steps) as obj:
        obj.fit(
            panel("train", 16),
            panel("dev", 6),
            rehearsal=rehearsal(n=4),
            folder=a.folder,
        )
        print("Selected step", verify_binding(a.folder)["picked"])
        held = panel("test", 4, paraphrase=True)
        record = obj.screen(a.folder, held, guards=rehearsal(54, 4))
        for key in ("before", "after"):
            p = record[key]["profile"]
            print(
                key,
                {k: p[k] for k in ("complete", "flips", "invalid", "order", "joint")},
            )
        print("Screen", record["passed"], "lost", record["losses"], "base restored")
        try:
            obj.load_candidate(a.folder)
            prompt = held[0]["role"][0]["prompt"]
            print(prompt, obj.generate([prompt])[0])
            observations, axes = obj.intervene(held)
            print("Hidden contrast shape", axes.shape)
            for k in observations[0]["runs"]:
                count = lambda i: sum(
                    sum(x["runs"][k]["correct"]) for x in observations[i::2]
                )
                print(k, "role", count(0), "order", count(1))
        finally:
            obj.reset()


if __name__ == "__main__":
    main()
