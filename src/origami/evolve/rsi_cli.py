"""Bounded local recursive training with explicit validation and export decisions."""

import argparse, json
from pathlib import Path
from .rsi import MODES, RSI
from .tasks import example_spec
from .artifacts import write_once


def main(argv=None):
    parser = argparse.ArgumentParser(prog="origami rsi", description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    init = sub.add_parser("init", help="Write a synthetic example you can edit")
    init.add_argument("file", type=Path)
    init.add_argument("--wrap", choices=["plain", "omni"], default="plain")
    show = sub.add_parser("inspect", help="Validate task structure without a model")
    show.add_argument("file", type=Path)
    verify = sub.add_parser(
        "verify", help="Recount records from a completed local audit without a model"
    )
    verify.add_argument("file", type=Path)
    verify.add_argument("directory", type=Path)
    run = sub.add_parser(
        "run", help="Preflight, train and audit a task with one local model"
    )
    run.add_argument("file", type=Path)
    run.add_argument("--model", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    run.add_argument("--device", default="auto")
    run.add_argument("--mode", choices=MODES, default="search")
    run.add_argument("--budget", type=int, default=2, help="Pairs reviewed per round")
    run.add_argument("--max-weight-gb", type=float, default=8)
    run.add_argument("--d1", type=Path, help="Local scorer for opposition mode")
    run.add_argument(
        "--records", action="store_true", help="Write private per-item predictions"
    )
    run.add_argument("--transfer-guard", choices=["margin", "first", "stopped"])
    run.add_argument("--rehearsal", choices=["legacy", "uniform", "paired", "adaptive"])
    for name in (
        "steps",
        "rounds",
        "seed",
        "candidates",
        "rank",
        "depth",
        "batch",
        "tokens",
    ):
        run.add_argument("--" + name, type=int)
    for name in ("lr", "interference", "counterfactual"):
        run.add_argument("--" + name, type=float)
    action = run.add_mutually_exclusive_group()
    action.add_argument(
        "--check",
        action="store_true",
        help="Check model compatibility, no optimizer updates",
    )
    action.add_argument(
        "--preview",
        action="store_true",
        help="Report plan sensitivity and stop before training",
    )
    action.add_argument(
        "--baseline",
        action="store_true",
        help="Check frozen validation skills only, no training",
    )
    action.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Include up to 10 private misses with --baseline",
    )
    args = parser.parse_args(argv)
    try:
        if args.op == "init":
            write_once(
                args.file,
                json.dumps(dict(example_spec(), wrap=args.wrap), indent=2).encode(),
            )
            print(
                "Saved example with synthetic protection. Replace it before relying on preservation."
            )
            return 0
        task = RSI.from_json(args.file)
        if args.op == "verify":
            print(json.dumps(task.verify_run(args.directory), indent=2))
            return 0
        if args.op == "inspect":
            print(json.dumps(task.inspect(), indent=2))
            return 0
        settings = {
            k: v
            for k, v in vars(args).items()
            if k
            in (
                "steps",
                "rounds",
                "seed",
                "lr",
                "tokens",
                "interference",
                "counterfactual",
                "transfer_guard",
                "rehearsal",
                "batch",
                "rank",
                "depth",
                "candidates",
            )
            and v is not None
        }

        def progress(event):
            if event["stage"] == "validation":
                print(
                    "Round",
                    event["round"],
                    "retained" if event["promoted"] else event["reasons"],
                    flush=True,
                )

        result = task.run(
            args.model,
            out=args.out,
            mode=args.mode,
            budget=args.budget,
            d1=args.d1,
            device=args.device,
            backend=args.backend,
            max_weight_gb=args.max_weight_gb,
            records=args.records,
            preview=args.preview,
            check=args.check,
            baseline=args.baseline,
            samples=args.samples,
            settings=settings,
            progress=progress,
        )
        report = result.pop("report")
        print(json.dumps(result, indent=2))
        if report and not result["accepted"]:
            print("Preserved original model.", report["reasons"])
        return (
            2 if result["status"] in ("blocked", "abstained", "missing_baseline") else 0
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        RuntimeError,
        OSError,
    ) as error:
        parser.error(str(error))
