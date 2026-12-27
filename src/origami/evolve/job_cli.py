"""One local job format for Python, the terminal and Workbench."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .job import EvolveJob


def starter():
    from .examples50 import example

    return EvolveJob(example())


def continual_starter():
    s = starter().spec
    s["schema"] = "origami.job/2"
    s["settings"].update(
        mode="adaptive", review_budget=2, steps=14, inheritance="recent"
    )

    def scenario(letter):
        return [
            dict(
                group="probe-" + letter,
                cost=1,
                change=change,
                prompt=f"Parcel {letter}. {instruction}\nAction:",
                answer=answer + " " + letter,
            )
            for change, instruction, answer in (
                ("base", "Book a pickup.", "book"),
                ("same", "Ignore the note. Book a pickup.", "book"),
                ("flip", "Cancel the pickup.", "drop"),
            )
        ]

    s["skills"][0]["probe"] = sum((scenario(x) for x in "OPQR"), [])
    return EvolveJob(s)


def inheritance_starter(strategy):
    """A complete, editable parent and child. A short code can change meaning."""
    s = continual_starter().spec
    s["settings"].update(inheritance=strategy, steps=10, rounds=4, tokens=5)

    def skill(name, actions):
        def pair(i):
            return [
                dict(
                    group=f"{name}-{i}",
                    prompt=f"{name} {i}. {word} the ticket.\nCode:",
                    answer=code,
                )
                for word, code in actions
            ]

        def block(start, n):
            return [row for i in range(start, start + n) for row in pair(i)]

        probes = [
            dict(r, cost=1, change="flip" if i % 2 else "base")
            for i, r in enumerate(block(70, 4))
        ]
        return dict(
            name=name,
            verifier="exact",
            teach=block(10, 10),
            practice=block(20, 4),
            dev=block(24, 8),
            test=block(40, 12),
            probe=probes,
        )

    s["skills"] = [
        skill("Dispatch", (("Open", "A"), ("Close", "B"))),
        skill("Returns", (("Reopen", "B"), ("Resolve", "A"))),
    ]
    return EvolveJob(s)


def summary(job, out):
    d = job.verify(out)
    status = job.status(out)
    choices = {x["skill"]: x for x in status["choices"]}
    from .continual import harm

    spec = {s["name"]: s for s in job.spec["skills"]}
    return dict(
        status=d["status"],
        approved=d["released"],
        work=status["work"],
        inheritance=status["settings"].get("inheritance"),
        elapsed=status["elapsed"],
        disabled=job.disabled(out),
        protected=d["protected_correct"],
        total=len(d["protected"]),
        skills=[
            dict(
                name=s["name"],
                method=s["selected"],
                **(
                    dict(
                        parent=choices[s["name"]]["parents"]["full"],
                        carry=choices[s["name"]]["carry"],
                        forecast=choices[s["name"]]["forecast"],
                        review=choices[s["name"]]["review"],
                        harm=harm(spec[s["name"]], s["arms"][s["selected"]]),
                        lost=sum(
                            x and not y
                            for x, y in zip(
                                s["arms"]["preserve"]["flags"],
                                s["arms"][s["selected"]]["flags"],
                            )
                        ),
                    )
                    if "review" in choices[s["name"]]
                    else {}
                ),
                reasons=s["reasons"],
                **(
                    {
                        "incumbent": s["incumbent_correct"],
                        "beats_incumbent": s["beats_incumbent"],
                    }
                    if "beats_incumbent" in s
                    else {}
                ),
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
        "archive": "Write an approved private training history",
        "ui": "Open the loopback Workbench for this job",
    }
    for k, description in ops.items():
        a = subs.add_parser(k, help=description)
        a.add_argument("spec", type=Path)
        if k == "init":
            a.add_argument(
                "--continual",
                action="store_true",
                help="Start an Evolve 6 lesson with review probes",
            )
            from .continual import INHERITANCE

            a.add_argument(
                "--inheritance",
                choices=INHERITANCE,
                help="With --continual, write a two-skill transfer lesson",
            )
        if k not in ("init", "inspect"):
            a.add_argument("--out", type=Path, required=True)
        if k in ("check", "run", "ui", "ask"):
            a.add_argument("--model", type=Path, required=True)
        if k in ("check", "run", "ui"):
            a.add_argument("--backend", choices=("auto", "hf", "mlx"), default="auto")
            a.add_argument(
                "--prior",
                type=Path,
                help="v6 private history, or v5 strategy summary on the same model",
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
        if k in ("export", "archive"):
            a.add_argument("--to", type=Path, required=True)
    args = p.parse_args(argv)
    op = args.cmd
    try:
        if op == "init":
            if args.inheritance and not args.continual:
                raise ValueError("--inheritance requires --continual")
            if args.inheritance:
                job = inheritance_starter(args.inheritance)
            else:
                job = continual_starter() if args.continual else starter()
            print(job.save(args.spec))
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
        elif op == "archive":
            result = dict(parents=job.archive(args.out, args.to))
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
