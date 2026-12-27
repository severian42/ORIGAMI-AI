"""CLI for built-in checks. Custom Python verifiers stay in application code."""

import argparse
import json
from pathlib import Path

from ..job import EvolveJob
from ..artifacts import write_once
from . import reporting


def _read(path):
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Limit each evidence file to 64 MiB")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False).encode()
    if len(payload) > 64 * 1024 * 1024:
        raise ValueError("Reduce evidence size to 64 MiB or less")
    write_once(path, payload)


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
    doctor = commands.add_parser(
        "doctor", help="Check packages, device and optional local checkpoint"
    )
    doctor.add_argument("--backend", choices=("mlx", "hf"), required=True)
    doctor.add_argument("--model", type=Path)
    demo = commands.add_parser(
        "workshop", help="Create a print shop course and separate external panel"
    )
    demo.add_argument("directory", type=Path)
    recount = commands.add_parser(
        "recount", help="Rescore saved external answers offline"
    )
    recount.add_argument("panel", type=Path)
    recount.add_argument("record", type=Path)
    course_commands = {
        "init",
        "inspect",
        "train",
        "verify",
        "recheck",
        "audit",
        "foundation",
        "evaluate",
    }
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
        "audit",
        "foundation",
        "evaluate",
        "pairs",
        "ready",
    ):
        cmd = commands.add_parser(action)
        if action in course_commands:
            cmd.add_argument("course", type=Path)
        if action not in ("init", "inspect"):
            cmd.add_argument("--run", type=Path, required=True)
        if action in (
            "train",
            "status",
            "verify",
            "dashboard",
            "export",
            "audit",
            "ask",
            "recheck",
            "ready",
        ):
            cmd.add_argument(
                "--require",
                action="append",
                required=action == "ready",
                metavar="SKILL",
                help="Repeat once per required route. Exit 2 if any are missing",
            )
        if action == "audit":
            cmd.add_argument("--bundle", type=Path)
            cmd.add_argument("--sha256")
        if action == "pairs":
            cmd.add_argument(
                "--course",
                type=Path,
                help="Verify the course and attach private qualification group IDs",
            )
        if action == "evaluate":
            cmd.add_argument("--panel", type=Path, required=True)
        if action in (
            "inspect",
            "train",
            "ask",
            "recheck",
            "audit",
            "foundation",
            "evaluate",
        ):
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
        if action in ("dashboard", "export", "pairs", "evaluate"):
            cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    try:
        required = getattr(a, "require", None)
        if required is not None:
            reporting.names(required)
        if a.command == "doctor":
            from .inspection import doctor

            result = doctor(a.backend, a.model)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 2
        if a.command == "workshop":
            from .workshop import workshop

            course, panel = workshop()
            a.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
            course.save(a.directory / "course.json")
            _save(a.directory / "external.json", panel)
            print(a.directory)
            return 0
        if a.command == "recount":
            from .external import score

            record = _read(a.record)
            result = score(_read(a.panel), record)
            if result != record["summary"]:
                raise ValueError("External summary disagrees with saved rows")
            print(json.dumps(result, indent=2))
            return 0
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
            if a.command == "audit":
                result = runtime.audit_serving(
                    job, bundle=a.bundle, sha256=a.sha256, required=required
                )
            elif a.command == "foundation":
                result = runtime.compare_foundation(job)
            elif a.command == "evaluate":
                if a.out.exists() or a.out.is_symlink():
                    raise ValueError("Use a fresh output path")
                record = runtime.evaluate_panel(job, _read(a.panel))
                _save(a.out, record)
                result = {k: v for k, v in record.items() if k != "rows"}
            elif a.command == "train":
                result = runtime.learn(job, pause_after=a.pause_after)
            elif a.command == "recheck":
                result = dict(replayed=runtime.recheck(job))
            elif a.command == "inspect":
                result = runtime.inspect(job)
            else:
                result = dict(verified=runtime.verify(job))
        elif a.command == "pairs":
            _save(
                a.out,
                dict(
                    schema="origami.pairs/1",
                    rows=runtime.paired_results(
                        EvolveJob.from_json(a.course) if a.course else None
                    ),
                ),
            )
            result = dict(report=str(a.out))
        elif a.command == "ready":
            result = dict(readiness=runtime.readiness(required))
        elif a.command == "status":
            result = runtime.report()
        elif a.command == "ask":
            with runtime.serve(required=required) as ask:
                result = dict(draft=ask(a.skill, [a.prompt])[0])
        elif a.command in ("enable", "disable"):
            runtime.activate(a.skill, getattr(a, "revision", None))
            result = runtime.report()["active"]
        elif a.command == "export":
            result = dict(sha256=runtime.export(a.out, required=required))
        elif a.command == "dashboard":
            result = dict(report=str(runtime.dashboard(a.out, required=required)))
        if required is not None and a.command != "ready":
            result["readiness"] = runtime.readiness(required)
        if a.command in ("train", "status", "evaluate"):
            result = dict(deployment=reporting.headline(result), **result)
        print(json.dumps(result, indent=2))
        if (required is not None or a.command == "evaluate") and not result[
            "readiness"
        ]["ready"]:
            return 2
        if a.command == "audit" and not result["passed"]:
            return 2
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
