"""Offline CLI. Plan with no model, or run a supported native reader."""

import argparse, json, sys
from pathlib import Path
from . import InferenceEngine, Timeline
from .context import MODES

DEMO = dict(
    question="Where is the lead of Project Indigo based?",
    choices=["Oslo", "Lima"],
    documents=[
        "Mira leads Project Indigo.",
        "Mira is based in Oslo.",
        "Ravi is based in Lima.",
        "Project Indigo has a new lead.",
        "Project Indigo changed its logo.",
    ],
)


def main(argv=None):
    p = argparse.ArgumentParser(prog="origami-free")
    p.add_argument("action", choices=["demo", "ask", "plan"])
    p.add_argument("file", nargs="?", help="Request JSON path or - for stdin")
    p.add_argument("--model")
    p.add_argument("--memory")
    p.add_argument("--mode", choices=MODES, default="auto")
    p.add_argument("--at", type=int)
    p.add_argument("--history", action="store_true")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("-k", type=int)
    opts = p.parse_args(argv)
    try:
        if opts.action == "demo":
            if opts.memory or opts.file:
                p.error("Use ask or plan with your own inputs")
            r = DEMO
        else:
            if not opts.file:
                p.error("Request file required")
            r = (
                json.load(sys.stdin)
                if opts.file == "-"
                else json.loads(Path(opts.file).read_text())
            )
        if not isinstance(r, dict):
            p.error("Supply a JSON object")
        if opts.memory and "documents" in r:
            p.error("Use either --memory or documents")
        memory = (
            Timeline.load(opts.memory)
            if opts.memory
            else Timeline(r.get("documents", []))
        )
        k = opts.k if opts.k is not None else 2 if opts.action == "demo" else 6
        params = dict(
            question=r["question"],
            choices=r.get("choices", []),
            mode=opts.mode,
            at=opts.at,
            history=opts.history,
        )
        with InferenceEngine(
            opts.model, memory=memory, k=k, context=opts.budget
        ) as engine:
            if opts.action == "plan" or (opts.action == "demo" and not opts.model):
                if opts.feedback:
                    p.error("Feedback requires model execution")
                result = engine.plan(**params)
            else:
                result = engine.ask(
                    **params,
                    feedback=opts.feedback,
                    explain=opts.explain,
                    max_tokens=opts.max_tokens
                )
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OSError,
        ImportError,
        ArithmeticError,
        MemoryError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
