"""Bounded local recursive training with explicit validation and export decisions."""

import argparse, json
from pathlib import Path
from .rsi import MODES, RSI
from .inquiry import ProbeSpace
from .recursive import RecursiveLearner
from .tasks import example_spec
from .artifacts import write_once


def _probes(path):
    if path.stat().st_size > 4_000_000:
        raise ValueError("Oversized probe table")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or "profiles" not in data:
        raise ValueError("Supply a profiles object and optional costs and importance")
    return ProbeSpace(**data)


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
    learn = sub.add_parser(
        "learn", help="Fit a bounded strategy from 2–32 labelled source lessons"
    )
    learn.add_argument(
        "--source",
        nargs=2,
        action="append",
        type=Path,
        metavar=("TASK", "PROBES"),
        required=True,
    )
    learn.add_argument("--budget", type=int, default=2)
    transfer = sub.add_parser(
        "transfer",
        help="Use a frozen recipe with one fresh task, saving private predictions",
    )
    transfer.add_argument("directory", type=Path)
    transfer.add_argument("file", type=Path)
    transfer.add_argument("probes", type=Path)
    for cmd in (learn, transfer):
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
        cmd.add_argument("--device", default="auto")
        cmd.add_argument("--max-weight-gb", type=float, default=8)
        cmd.add_argument("--seed", type=int, default=42)
    audit = sub.add_parser(
        "verify-sources", help="Check a local strategy and recount its source decisions"
    )
    audit.add_argument("directory", type=Path)
    adapt = sub.add_parser(
        "adapt",
        help="Select a format strategy from development data and audit the winner",
    )
    adapt.add_argument("file", type=Path)
    adapt.add_argument("--model", required=True)
    adapt.add_argument("--out", required=True, type=Path)
    adapt.add_argument(
        "--objectives",
        nargs="+",
        default=["augment", "consistency", "worst", "relational"],
    )
    adapt.add_argument("--rates", nargs="+", type=float)
    adapt.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    adapt.add_argument("--device", default="auto")
    for arg in ("steps", "rounds", "depth", "rank", "batch", "seed"):
        adapt.add_argument("--" + arg, type=int)
    adapt.add_argument("--max-weight-gb", type=float, default=8)
    adapt.add_argument(
        "--rule", choices=["adaptive", "joint", "mean", "no_margin"], default="adaptive"
    )
    recount = sub.add_parser(
        "verify-adaptation", help="Recount an adaptive selection and any final decision"
    )
    recount.add_argument("file", type=Path)
    recount.add_argument("directory", type=Path)
    run = sub.add_parser(
        "run", help="Preflight, train and audit a task with one local model"
    )
    run.add_argument("file", type=Path)
    run.add_argument("--model", required=True)
    run.add_argument(
        "--probes", type=Path, help="Unlabelled hypothesis profiles for --mode inquiry"
    )
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    run.add_argument("--device", default="auto")
    run.add_argument("--mode", choices=MODES, default=None)
    run.add_argument("--budget", type=int, default=2, help="Pairs reviewed per round")
    run.add_argument("--max-weight-gb", type=float, default=8)
    run.add_argument("--d1", type=Path, help="Local scorer for opposition mode")
    run.add_argument(
        "--records", action="store_true", help="Write private per-item predictions"
    )
    run.add_argument(
        "--format-objective",
        choices=("random", "augment", "consistency", "worst", "relational"),
    )
    run.add_argument("--format-weight", type=float)
    from .curriculum import OBJECTIVES

    run.add_argument(
        "--curriculum",
        choices=OBJECTIVES[1:],
        help="Override the objective of a compiled relational curriculum",
    )
    run.add_argument("--geometry-weight", type=float)
    run.add_argument(
        "--receiver-weight",
        type=float,
        help="Supervised reciprocal objective on declared pairs",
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
        if args.op in ("learn", "transfer"):
            options = dict(
                out=args.out,
                backend=args.backend,
                device=args.device,
                seed=args.seed,
                max_weight_gb=args.max_weight_gb,
            )
        if args.op == "learn":
            if not 2 <= len(args.source) <= 32:
                raise ValueError("Use 2–32 source tasks")
            skills = [(RSI.from_json(t), _probes(p)) for t, p in args.source]
            learner = RecursiveLearner.fit(
                args.model, skills, budget=args.budget, **options
            )
            print(
                json.dumps(
                    dict(
                        strategy=learner.strategy.as_dict(),
                        work=learner.verify_sources(args.out),
                    ),
                    indent=2,
                )
            )
            return 0
        if args.op in ("transfer", "verify-sources"):
            learner = RecursiveLearner.load(args.directory / "recipe.json")
            work = learner.verify_sources(args.directory)
            if args.op == "verify-sources":
                print(json.dumps(work, indent=2))
                return 0
            result = learner.run(
                args.model, RSI.from_json(args.file), _probes(args.probes), **options
            )
            result.pop("report")
            print(json.dumps(result, indent=2))
            return 0 if result["accepted"] else 2
        task = RSI.from_json(args.file)
        if args.op == "verify-adaptation":
            print(json.dumps(task.verify_adaptation(args.directory), indent=2))
            return 0
        if args.op == "adapt":
            settings = {
                k: v
                for k, v in vars(args).items()
                if k in ("steps", "rounds", "rank", "depth", "batch", "seed")
                and v is not None
            }
            result = task.adapt(
                args.model,
                out=args.out,
                objectives=args.objectives,
                rates=args.rates,
                backend=args.backend,
                device=args.device,
                max_weight_gb=args.max_weight_gb,
                rule=args.rule,
                settings=settings,
            )
            result.pop("comparison")
            print(json.dumps(result, indent=2))
            return 0 if result["accepted"] else 2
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
                "format_objective",
                "format_weight",
                "curriculum",
                "geometry_weight",
                "receiver_weight",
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
            inquiry=_probes(args.probes).inquiry() if args.probes else None,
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
