"""CLI for built-in checks. Custom Python verifiers stay in application code."""

import argparse
import json
from pathlib import Path

from ..job import EvolveJob
from .engine import LearningRuntime, MODES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="origami runtime", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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
        if action in ("inspect", "train"):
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
            history=getattr(a, "history", "both"),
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
