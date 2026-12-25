"""One local job format for Python, the terminal and Workbench."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .job import EvolveJob


def starter():
    from .examples50 import example

    return EvolveJob(example())


def summary(job, out):
    d = job.verify(out)
    return dict(
        status=d["status"],
        approved=d["released"],
        disabled=job.disabled(out),
        protected=d["protected_correct"],
        total=len(d["protected"]),
        skills=[
            dict(
                name=s["name"],
                method=s["selected"],
                reasons=s["reasons"],
                forced_lost=s["forced_lost"],
                earlier_lost=sum(r["lost"] for r in s["prior"].values()),
                baseline=s["arms"]["preserve"]["correct"],
                **{
                    k: s["arms"][s["selected"]][k]
                    for k in ("correct", "n", "both", "unavailable")
                },
            )
            for s in d["skills"]
        ],
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="origami job",
        description="Run a private, reviewable learning sequence on a local model.",
    )
    subs = p.add_subparsers(dest="cmd", required=True)
    ops = {
        "init": "Write an editable dispatch lesson",
        "inspect": "Validate the job and counts",
        "check": "Check the model, token budget and splits",
        "run": "Train or resume from a completed skill",
        "status": "Inspect development and costs",
        "verify": "Recheck stored decisions without loading the model",
        "enable": "Enable an approved route",
        "disable": "Suspend a route and its dependents",
        "ask": "Run one enabled route",
        "export": "Copy approved skills to a new private directory",
        "ui": "Open the loopback Workbench for this job",
    }
    for k, description in ops.items():
        a = subs.add_parser(k, help=description)
        a.add_argument("spec", type=Path)
        if k not in ("init", "inspect"):
            a.add_argument("--out", type=Path, required=True)
        if k in ("check", "run", "ui", "ask"):
            a.add_argument("--model", type=Path, required=True)
        if k in ("check", "run", "ui"):
            a.add_argument("--backend", choices=("auto", "hf", "mlx"), default="auto")
            a.add_argument(
                "--prior",
                type=Path,
                help="Reuse previous strategy statistics on this model",
            )
        if k == "run":
            a.add_argument("--pause-after", type=int, help="Absolute skill count")
        if k == "ui":
            a.add_argument("--port", type=int, default=0)
        if k in ("ask", "enable", "disable"):
            a.add_argument(
                "--skill", required=k != "ask", help="Omit for the base model in ask"
            )
        if k == "ask":
            a.add_argument("--prompt", required=True)
        if k == "export":
            a.add_argument("--to", type=Path, required=True)
    args = p.parse_args(argv)
    op = args.cmd
    try:
        if op == "init":
            print(starter().save(args.spec))
            return 0
        job = EvolveJob.from_json(args.spec)
        if op == "inspect":
            result = job.inspect()
        elif op == "ui":
            from ..workbench.jobs import serve

            return serve(job, args.model, args.out, args.backend, args.prior, args.port)
        elif op in ("check", "run"):
            result = job.run(
                args.model,
                out=args.out,
                backend=args.backend,
                prior=args.prior,
                preflight=op == "check",
                pause_after=getattr(args, "pause_after", None),
                progress=lambda item: print(
                    json.dumps(item), file=sys.stderr, flush=True
                ),
            )
            if result["status"] in ("blocked", "accepted"):
                result = summary(job, args.out)
        elif op == "status":
            result = job.status(args.out)
        elif op == "verify":
            result = summary(job, args.out)
        elif op == "ask":
            with job.serve(args.model, args.out) as run:
                result = dict(answer=run(args.skill, [args.prompt])[0])
        elif op == "export":
            result = dict(routes=job.export(args.out, args.to))
        else:
            result = dict(
                disabled=job.route(args.out, args.skill, enabled=op == "enable")
            )
        print(json.dumps(result, indent=2))
        return 2 if result.get("status") == "blocked" else 0
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ArithmeticError,
        OSError,
        ImportError,
    ) as err:
        print("Job failed. " + str(err), file=sys.stderr)
        return 1
