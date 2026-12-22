"""Fit a local decoder. Save only if the independent release criteria pass."""

from origami.learning import GenerativeTrainer, GenerationSettings
from pathlib import Path
import argparse, json
from cases import training, tests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--data", type=Path, help="JSON with train, replay, monitor and test"
    )
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--strategy",
        choices=["sft", "replay", "distill", "relational"],
        default="relational",
    )
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--check-every", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tokens", type=int)
    p.add_argument("--stop", choices=["line", "eos"])
    p.add_argument("--max-length", type=int, default=256)
    args = p.parse_args()
    if args.data:
        data = json.loads(args.data.read_text(encoding="utf-8"))
        train, replay, monitor, test = (
            data["train"],
            data.get("replay", []),
            data["monitor"],
            data["test"],
        )
    else:
        train, monitor, replay = training()
        test = tests()
    cfg = GenerationSettings(
        strategy=args.strategy,
        lr=args.lr,
        steps=args.steps,
        check_every=args.check_every,
        batch=args.batch,
        replay_batch=min(6, len(replay)),
        max_length=args.max_length,
        tokens=args.tokens if args.tokens is not None else (64 if args.data else 10),
        stop=args.stop or ("eos" if args.data else "line"),
    )
    args.output.mkdir()
    with GenerativeTrainer(args.model, device=args.device) as trainer:
        fit = trainer.fit(train, monitor, replay=replay, settings=cfg)
        print(fit["parameters"], "trainable parameters, selected step", fit["selected"])
        scores = trainer.audit(test)
        trainer.save_report(args.output / "run.json")
        for name, v in scores.items():
            print(
                name,
                "correct",
                v["correct"],
                "of",
                v["n"],
                "lost",
                v["lost"],
                "gained",
                v["gained"],
            )
        passed = trainer.acceptance()
        if not passed["passed"]:
            print("Original model preserved.", ", ".join(passed["reasons"]))
            return 2
        print("Standalone checkpoint", trainer.save_verified(args.output / "model"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
