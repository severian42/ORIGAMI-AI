"""CLI for built-in checks. Custom Python verifiers stay in application code."""

import argparse
import json
from pathlib import Path

from ..job import EvolveJob
from .engine import LearningRuntime, MODES
from .mastery import RelationalMasteryGate
from .transfer import LearningOutcome, verify_compounding


def main(argv=None):
    parser = argparse.ArgumentParser(prog="origami runtime", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    study = commands.add_parser(
        "compare", help="Compare matched JSON arrays of LearningOutcome records"
    )
    study.add_argument("treatment", type=Path)
    study.add_argument("control", type=Path)
    study.add_argument("--warmup", type=int, default=2)
    study.add_argument("--minimum-points", type=float, default=5)
    study.add_argument("--require-emphasis", action="store_true")
    course_commands = {"init", "inspect", "train", "verify", "recheck"}
    for action in (
        "init",
        "inspect",
        "train",
        "status",
        "verify",
        "recheck",
        "ask",
        "enable",
        "disable",
        "export",
        "dashboard",
    ):
        cmd = commands.add_parser(action)
        if action in course_commands:
            cmd.add_argument("course", type=Path)
        if action not in ("init", "inspect"):
            cmd.add_argument("--run", type=Path, required=True)
        if action in ("inspect", "train", "ask", "recheck"):
            cmd.add_argument("--model", type=Path, required=True)
            cmd.add_argument("--backend", choices=("mlx", "hf", "auto"), default="auto")
        if action == "init":
            cmd.add_argument(
                "--mastery",
                action="store_true",
                help="Create an example with structured transformation panels",
            )
        if action in ("inspect", "train"):
            cmd.add_argument(
                "--mastery",
                type=float,
                nargs="?",
                const=1.0,
                metavar="FRACTION",
                help="Require a fraction of complete 12-request families (default 1 when enabled)",
            )
            cmd.add_argument(
                "--history",
                choices=MODES,
                default="reset",
                help="Transfer across lessons (default: reset)",
            )
        if action == "train":
            cmd.add_argument("--pause-after", type=int)
        if action in ("ask", "enable", "disable"):
            cmd.add_argument("--skill", required=True)
        if action == "ask":
            cmd.add_argument("--prompt", required=True)
        if action == "enable":
            cmd.add_argument("--revision", required=True)
        if action in ("dashboard", "export"):
            cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    try:
        if a.command == "compare":

            def outcomes(path):
                if path.stat().st_size > 16 * 1024 * 1024:
                    raise ValueError("Limit each study file to 16 MiB")
                items = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(items, list):
                    raise ValueError("Expected a JSON array of outcomes")
                return [LearningOutcome(**r) for r in items]

            decision = verify_compounding(
                outcomes(a.treatment),
                outcomes(a.control),
                warmup=a.warmup,
                minimum_points=a.minimum_points,
                require_emphasis=a.require_emphasis,
            )
            print(json.dumps(decision, allow_nan=False, indent=2))
            return 0 if decision["passed"] else 2
        if a.command == "init" and a.mastery:
            from .starter import starter

            starter().save(a.course)
            print(a.course)
            return 0
        if a.command == "init":
            from ..job_cli import continual_starter

            spec = continual_starter().spec
            spec["settings"].pop("inheritance")
            EvolveJob(spec).save(a.course)
            print(a.course)
            return 0
        runtime = LearningRuntime(
            getattr(a, "model", "offline"),
            directory=getattr(a, "run", "."),
            backend=getattr(a, "backend", "auto"),
            history=getattr(a, "history", "reset"),
            mastery=(
                RelationalMasteryGate(a.mastery)
                if getattr(a, "mastery", None) is not None
                else None
            ),
        )
        if a.command in course_commands:
            job = EvolveJob.from_json(a.course)
            if a.command == "train":
                result = runtime.learn(job, pause_after=a.pause_after)
            elif a.command == "recheck":
                result = dict(replayed=runtime.recheck(job))
            elif a.command == "inspect":
                result = runtime.inspect(job)
            else:
                result = dict(verified=runtime.verify(job))
        elif a.command == "status":
            result = runtime.report()
        elif a.command == "ask":
            with runtime.serve() as ask:
                result = dict(draft=ask(a.skill, [a.prompt])[0])
        elif a.command in ("enable", "disable"):
            runtime.activate(a.skill, getattr(a, "revision", None))
            result = runtime.report()["active"]
        elif a.command == "export":
            result = dict(sha256=runtime.export(a.out))
        elif a.command == "dashboard":
            result = dict(report=str(runtime.dashboard(a.out)))
        print(json.dumps(result, indent=2))
        if a.command == "train" and not result["active"]:
            return 2
        return 0
    except (
        ImportError,
        RuntimeError,
        OverflowError,
        TypeError,
        ValueError,
        OSError,
        KeyError,
    ) as exc:
        parser.error(str(exc))
