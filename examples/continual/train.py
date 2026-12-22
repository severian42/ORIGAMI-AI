"""Local user workflow. Supply your own two-choice tasks. See docs/LEARNING.md."""

import argparse, json
from pathlib import Path
from origami.learning import AdaptiveTrainer, Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("lessons", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--strategy", default="distill")
    parser.add_argument("--max-drop", type=float, default=0.03)
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.lessons.read_text(encoding="utf-8"))
    cfg = Settings(strategy=args.strategy, max_drop=args.max_drop)
    if not 1 <= len(data["tasks"]) <= 16:
        raise ValueError("Supply one to sixteen tasks")
    args.out.mkdir()
    with AdaptiveTrainer(args.checkpoint, settings=cfg, device=args.device) as trainer:
        if "protect" in data:
            print("Protected decisions", trainer.protect(data["protect"]))
        for task in data["tasks"]:
            stage = trainer.fit_task(task["name"], task["train"], task["monitor"])
            print(stage["skill"], stage["action"], stage["selected"])
        result = trainer.audit({t["name"]: t["test"] for t in data["tasks"]})
        for k, r in result.items():
            print(
                k,
                "base",
                r["history"][0]["accuracy"],
                "final",
                r["history"][-1]["accuracy"],
                "lost",
                r["retention"]["lost"],
            )
        trainer.save_report(args.out / "run.json")
        trainer.save_update(args.out / "decision.safetensors")
        if args.standalone:
            trainer.save_pretrained(args.out / "model")


if __name__ == "__main__":
    main()
