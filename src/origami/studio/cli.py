"""Unified local entry point. No weight download or application-wide configuration."""

import argparse, json, sys, platform, importlib.util
from pathlib import Path
from .session import Origami
from .routing import EXTENDED
from .inference import ROUTES, RETRIEVAL
from ..integrated.runtime import resolve

DEMO = dict(
    prompt="June has the key. Miles has the coin. Miles and June traded belongings. What does June hold now?",
    choices=["key", "coin"],
)


def doctor():
    from ..compiler import Compiler

    found = {}
    for k in ("smol", "lfm"):
        try:
            p = resolve(k)
            found[k] = all(
                (p / f).is_file() for f in ("config.json", "tokenizer.json")
            ) and any(p.glob("model*.safetensors"))
        except FileNotFoundError:
            found[k] = False
    from .. import __version__

    return dict(
        version=__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        profile=Compiler.load().meta,
        checkpoints_detected=found,
        modules={
            m: bool(importlib.util.find_spec(m))
            for m in ("numpy", "torch", "mlx", "mlx_lm", "tokenizers")
        },
    )


def parser():
    p = argparse.ArgumentParser(
        prog="origami",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""Start here
  origami runtime --help         Diagnose, teach and restore versioned local skills
  origami job --help             Learn and verify a sequence of skills
  origami rsi --help             Run a verified learning task with format checks
  origami evolve demo            See a verified skill and a blocked update
  origami ui                     Replay the local Workbench
  origami model info ./model     Inspect a frozen local checkpoint

Command groups
  origami investigate  Find an observation that distinguishes competing rules
  origami evolve      Prepare data, train, audit and reuse a local adapter
  origami model       Load, probe and generate with a frozen LLM
  origami ui          Explore recorded or live experiments
  origami accept      Check task outcomes and protected behavior
  origami evidence    Inspect causal audits
  origami intrinsic   Run calibrated comparisons
  origami legacy      Reproduce earlier experiments

Studio commands below use the training and compiler workflows.
Use origami model generate for the portable model session.""",
    )
    from .. import __version__

    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="op", required=True)
    for op, desc in [
        ("preview", "Inspect a context plan without loading weights"),
        ("generate", "Generate text from a request"),
        ("batch", "Process independent requests under a total budget"),
        ("learn", "Build a portable compiler capability"),
        ("promote", "Check a candidate and save only if it passes"),
        ("doctor", "Check local modules and checkpoint files"),
        ("demo", "Try a changing assignment"),
        ("inspect", "Verify and describe a saved bundle"),
        ("ask", "Answer one request"),
        ("compile", "Inspect the inferred dependencies"),
        ("evaluate", "Check labeled examples"),
        ("compare", "Compare a candidate against a reference"),
        ("calibrate", "Choose routes on pilot data"),
        ("fit", "Learn a new compiler"),
        ("adapt", "Update a compiler with labeled pairs"),
        ("train", "Fit a local LoRA adapter"),
    ]:
        q = sub.add_parser(op, help=desc)
        if op == "doctor":
            continue
        if op == "inspect":
            q.add_argument("bundle")
            continue
        opts = q.add_mutually_exclusive_group()
        opts.add_argument("--model", help="smol, lfm or local model directory")
        opts.add_argument("--bundle", help="Load a saved session")
        if op not in ("demo",):
            q.add_argument("file", help="JSON or JSONL path. Use - for JSON stdin")
        if op in ("ask", "generate", "batch", "preview", "evaluate", "demo"):
            q.add_argument("--settings", help="JSON file of session settings")
            q.add_argument("--attach", help="Verified compiler capability bundle")
        if op == "batch":
            q.add_argument("--max-reads", required=True, type=int)
            q.add_argument("--max-tokens-total", type=int)
        if op == "learn":
            q.add_argument("--update", action="store_true")
            q.add_argument("--out", required=True)
        if op == "promote":
            q.add_argument("--against", required=True)
            q.add_argument("--out", required=True)
            q.add_argument("--protect", action="append", default=[])
            q.add_argument("--min-coverage", type=float, default=1.0)
            q.add_argument("--max-errors", type=int, default=0)
        if op in ("ask", "generate", "demo", "evaluate", "compare", "calibrate"):
            q.add_argument("--token-budget", type=int)
            q.add_argument(
                "--max-calls", type=int, default=1 if op == "calibrate" else None
            )
        if op in ("demo", "ask", "evaluate", "generate"):
            q.add_argument("--route", choices=(*ROUTES, *EXTENDED), default="auto")
            q.add_argument("--max-tokens", type=int, default=64)
        if op in ("ask", "generate", "demo"):
            q.add_argument("--explain", action="store_true")
            if op != "demo":
                q.add_argument(
                    "--text",
                    action="store_true",
                    help="Read the positional argument as literal text",
                )
        if op == "compare":
            q.add_argument("--protect", action="append", default=[])
        if op == "compare":
            q.add_argument("--against", required=True, help="Reference bundle")
        if op in ("fit", "train", "adapt", "calibrate"):
            q.add_argument("--out", required=True, help="New bundle directory")
        if op in ("fit", "adapt"):
            q.add_argument("--contrast", type=float, default=0.0)
        if op == "fit":
            q.add_argument("--epochs", type=int, default=10)
        if op == "adapt":
            q.add_argument("--steps", type=int, default=16)
        if op == "calibrate":
            q.add_argument("--max-error", type=float, default=0.0)
            q.add_argument("--min-groups", type=int, default=3)
        if op == "train":
            q.add_argument("--validation", required=True)
            q.add_argument(
                "--method",
                choices=["ce", "hard", "relational", "adaptive"],
                default="ce",
            )
            q.add_argument(
                "--retrieval", choices=["direct", *RETRIEVAL], default="direct"
            )
            q.add_argument("--protect", action="append", default=[])
            for name, value in [
                ("steps", 24),
                ("interval", 8),
                ("batch-size", 8),
                ("rank", 8),
                ("layers", 4),
                ("seed", 42),
            ]:
                q.add_argument("--" + name, type=int, default=value)
            q.add_argument("--learning-rate", type=float, default=0.0004)
    return p


def run(opts):
    op = opts.pop("op")
    if op == "doctor":
        return doctor()
    bundle = opts.pop("bundle", None)
    app = Origami.load(bundle) if bundle else Origami(opts.pop("model", None))
    opts.pop("model", None)
    if op == "inspect":
        return app.describe()
    settings = opts.pop("settings", None)
    if settings:
        app.enable(**json.loads(Path(settings).read_text(encoding="utf8")))
    attached = opts.pop("attach", None)
    if attached:
        app.attach(attached)
    path = opts.pop("file", None)
    if opts.pop("text", False):
        path = dict(prompt=path)
    if path == "-":
        path = json.load(sys.stdin)
    if op == "batch":
        from .data import materialize

        return app.batch(materialize(path), **opts)
    if op == "promote":
        if not bundle:
            raise ValueError("Provide a candidate with --bundle")
        return app.promote(Origami.load(opts.pop("against")), path, **opts)
    if op in ("demo", "ask", "generate", "preview", "compile"):
        row = (
            DEMO
            if op == "demo"
            else json.loads(Path(path).read_text()) if isinstance(path, str) else path
        )
        if not isinstance(row, dict):
            raise ValueError("Supply one JSON object")
        text = row.get("prompt", row.get("text", row.get("question")))
        if op == "generate" and row.get("choices"):
            raise ValueError("Use ask for choices")
        if op == "preview":
            return app.preview(
                text, row.get("choices", ()), documents=row.get("documents", ())
            )
        if op == "compile":
            if row.get("documents") or row.get("docs"):
                raise ValueError("Compile requires a self-contained story")
            return app.compiler.compile(text, row["choices"])
        if "docs" in row:
            if (
                op != "ask"
                or row.get("choices")
                or row.get("documents")
                or opts["route"] != "auto"
            ):
                raise ValueError("Titled docs require an open question and auto route")
            return app.inference.ask_articles(
                text,
                row["docs"],
                max_calls=opts["max_calls"] if opts["max_calls"] is not None else 1,
                token_budget=opts["token_budget"],
                max_tokens=opts["max_tokens"],
            )
        return app.ask(
            text,
            row.get("choices", ()),
            documents=row.get("documents", ()),
            skill=row.get("skill", "default"),
            **opts,
        )
    if op == "evaluate":
        return app.evaluate(path, **opts)
    if op == "compare":
        return app.compare(Origami.load(opts.pop("against")), path, **opts)
    out = opts.pop("out")
    if Path(out).exists():
        raise FileExistsError(out)
    if op == "train":
        candidate = app.train(
            path,
            out=out,
            strategy=opts.pop("method"),
            preserve_capabilities=opts.pop("protect"),
            **opts,
        )
    else:
        if op == "learn":
            candidate = app.compile(path, **opts)
        elif op == "calibrate":
            candidate = app.calibrate(path, **opts)
        else:
            candidate = app.train.compiler(path, update=op == "adapt", **opts)
        candidate.save(out)
    return dict(saved=str(out), **candidate.describe())


def main(argv=None):
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "runtime":
        from ..evolve.runtime.cli import main as runtime_main
        return runtime_main(args[1:])
    if args and args[0] == "job":
        from ..evolve.job_cli import main as job_main
        return job_main(args[1:])
    if args and args[0] == "rsi":
        from ..evolve.rsi_cli import main as rsi_main
        return rsi_main(args[1:])
    if args and args[0] == "evolve":
        from ..evolve.cli import main as evolve_main

        return evolve_main(args[1:])
    argv = args
    p = parser()
    try:
        result = run(vars(p.parse_args(argv)))
        print(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
                ensure_ascii=False,
            )
        )
        # An unsuccessful promotion is a failure for shell automation.
        if result.get("accepted") is False:
            raise SystemExit(3)
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        ImportError,
        RuntimeError,
        ArithmeticError,
        MemoryError,
    ) as exc:
        p.error(str(exc))
