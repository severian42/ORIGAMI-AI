"""Command-line application."""

from pathlib import Path
import argparse, json
from . import Config, run, apply_recipe
from .data import load, prepare


def main(argv=None):
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "investigate":
        from .evolve.investigator_cli import main as investigate
        return investigate(args[1:])
    if args and args[0] == "runtime":
        from .evolve.runtime.cli import main as runtime_main
        return runtime_main(args[1:])
    if args and args[0] == "job":
        from .evolve.job_cli import main as job_main
        return job_main(args[1:])
    if args and args[0] == "rsi":
        from .evolve.rsi_cli import main as rsi_main
        return rsi_main(args[1:])
    if args and args[0] == "evolve":
        from .evolve.cli import main as evolve_main

        return evolve_main(args[1:])
    if args and args[0] == "accept":
        from .auditing.accept_cli import main as accept_main
        return accept_main(args[1:])
    if args and args[0] == "evidence":
        from .auditing.cli import main as evidence_main
        return evidence_main(args[1:])
    if args and args[0] == "ui":
        from .workbench.app import main as workbench_main
        return workbench_main(args[1:])
    if args and args[0] == "model":
        from .portable.cli import main as portable_main
        return portable_main(args[1:])
    if args and args[0] == "intrinsic":
        from .intrinsic.cli import main as internal_main
        return internal_main(args[1:])
    if args and args[0] == "legacy":
        return legacy(args[1:])
    if args and (
        args[0] in ("apply", "prepare", "plan", "audit", "tune")
        or (
            args[0] == "compare"
            and len(args) >= 3
            and not any(
                v.split("=")[0] in ("--against", "--bundle", "--model") for v in args
            )
        )
        or (
            args[0] == "ask"
            and any(
                v.split("=")[0]
                in (
                    "--choice",
                    "--memory",
                    "--plain",
                    "--adapter",
                    "--method",
                    "--plan",
                    "--rule",
                    "--views",
                    "--extract",
                    "--abstain",
                    "-k",
                    "--memory-limit",
                    "--max-length",
                )
                for v in args
            )
        )
        or any(v == "--data" or v.startswith("--data=") for v in args)
        or (
            args[0] == "demo"
            and any(v == "--out" or v.startswith("--out=") for v in args)
        )
    ):
        return legacy(args)
    from .studio.cli import main as studio_main

    return studio_main(args)


def legacy(argv=None):
    app = argparse.ArgumentParser(
        prog="origami",
        description="Measure, retrieve, verify and train local models.",
    )
    cmd = app.add_subparsers(dest="command", required=True)
    for name, desc in [
        ("demo", "Run the offline handwriting demo"),
        ("prepare", "Stratify independent JSONL examples"),
        ("inspect", "Check split boundaries and source sizes"),
        ("plan", "Measure pilot updates and export a recipe"),
        ("fit", "Plan and train a local LoRA adapter"),
        ("train", "Train a single mix without planning"),
        ("apply", "Train only from a saved recipe"),
    ]:
        p = cmd.add_parser(name, help=desc, description=desc)
        if name not in ("demo", "prepare"):
            p.add_argument("--data", required=True, type=Path)
        if name != "inspect":
            p.add_argument("--out", required=True, type=Path)
        if name not in ("apply", "inspect"):
            p.add_argument("--seed", type=int, default=42)
        if name == "prepare":
            p.add_argument("input")
        if name in ("fit", "plan", "train", "apply"):
            p.add_argument(
                "--model",
                required=True,
                type=Path,
                help="Local safetensors model directory",
            )
            p.add_argument(
                "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
            )
            p.add_argument("--threads", type=int, help="Torch CPU threads")
        if name == "apply":
            p.add_argument("--recipe", required=True)
        if name in ("plan", "fit", "train"):
            p.add_argument("--lr", type=float, default=0.0005)
            p.add_argument("--rank", type=int, default=8)
            p.add_argument(
                "--layers", type=int, help="Last N transformer layers, default all"
            )
            p.add_argument("--targets", default="q_proj,v_proj")
            p.add_argument("--max-length", type=int, default=256)
            p.add_argument("--eval-batch", type=int, default=4)
        if name == "train":
            p.add_argument(
                "--policy", choices=["balanced", "proportional"], default="balanced"
            )
            p.add_argument("--batch", type=int, default=8)
            p.add_argument("--steps", type=int, default=24)
            p.add_argument(
                "--train-only",
                action="store_true",
                help="Read train.jsonl only and skip evaluation",
            )
        if name == "fit":
            p.add_argument(
                "--compare",
                action="store_true",
                help="Train and test all unique finalist recipes",
            )
        if name in ("plan", "fit", "demo"):
            p.add_argument("--batch", type=int, default=8)
            p.add_argument("--pilot", type=int, default=6 if name == "demo" else 4)
            p.add_argument("--steps", type=int, default=40 if name == "demo" else 24)
            p.add_argument(
                "--risk",
                type=float,
                default=0.25,
                help="Fraction of utility assigned to the weakest gain",
            )
            p.add_argument(
                "--max-harm",
                type=float,
                help="Maximum loss increase per skill on the gate split",
            )
            p.add_argument("--margin", type=float, default=0.002)
            p.add_argument(
                "--weights",
                type=json.loads,
                help="JSON object with all skill names and nonnegative priorities",
            )
            p.add_argument(
                "--linear-only", action="store_true", help="Skip pair pilots"
            )
    from . import adapt

    adapt.register(cmd)
    from .integrated import commands

    commands.register(cmd)
    a = app.parse_args(argv)
    try:
        if getattr(a, "integrated", False):
            return commands.run(a)
        if a.command == "inspect":
            print(json.dumps(load(a.data)[1], indent=2))
            return
        if a.command == "prepare":
            print(json.dumps(prepare(a.input, a.out, a.seed), indent=2))
            return
        if getattr(a, "threads", None) is not None:
            import torch

            torch.set_num_threads(a.threads)
        if a.command == "adapt":
            return adapt.run(a)
        if a.command == "apply":
            apply_recipe(a.model, a.data, a.recipe, a.out, device=a.device)
            print("Adapter saved to", a.out)
            return
        if a.command == "train":
            from . import train

            result = train(
                a.model,
                a.data,
                a.out,
                seed=a.seed,
                policy=a.policy,
                steps=a.steps,
                batch=a.batch,
                evaluate=not a.train_only,
                device=a.device,
                lr=a.lr,
                rank=a.rank,
                layers=a.layers,
                targets=a.targets,
                max_length=a.max_length,
                eval_batch=a.eval_batch,
            )
            print(
                "Counts",
                dict(zip(result["recipe"]["sources"], result["recipe"]["counts"])),
            )
            if "mean" in result:
                print("Test loss", result["mean"])
            print("Adapter saved to", a.out / "model")
            return
        c = Config(
            batch=a.batch,
            pilot=a.pilot,
            steps=a.steps,
            risk=a.risk,
            seed=a.seed,
            margin=a.margin,
            weights=a.weights,
            max_harm=a.max_harm,
            pairs=not a.linear_only,
        )
        if a.command == "demo":
            from .ml import digits

            task = digits(a.seed)
        else:
            from .llm import LanguageTask

            task = LanguageTask(
                a.model,
                a.data,
                seed=c.seed,
                device=a.device,
                lr=a.lr,
                rank=a.rank,
                layers=a.layers,
                targets=a.targets,
                max_length=a.max_length,
                eval_batch=a.eval_batch,
                include_test=a.command == "fit",
            )
        r = run(
            task,
            a.out,
            c,
            compare=a.command == "demo" or getattr(a, "compare", False),
            plan_only=a.command == "plan",
            progress=lambda x: print(x, flush=True) if a.command != "demo" else None,
        )
        print(
            "Selected",
            r["recipe"]["policy"],
            dict(zip(r["recipe"]["sources"], r["recipe"]["counts"])),
        )
        print(r["recipe"]["reason"])
        print(
            "Planning updates",
            r["planning_steps"],
            "· all updates",
            sum(x["steps"] for x in r["calls"]),
        )
        if r["tests"]:
            print("Test loss", round(r["tests"]["selected"]["mean"], 5))
        print("Report", (a.out / "report.html").resolve())
    except ImportError as e:
        app.error(f"{e}. Install the demo or llm extra in this environment.")
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        app.error(str(e))
