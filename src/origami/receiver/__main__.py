"""Local plans, one-request inference, and explicit two-request probes."""

import argparse, json, sys
from pathlib import Path
from . import ReceiverEngine
from .gate import METHODS
from ..free import Timeline


def main(argv=None):
    p = argparse.ArgumentParser(prog="origami-receive")
    p.add_argument("action", choices=["demo", "plan", "ask", "probe"])
    p.add_argument("file", nargs="?", help="JSON file or - for stdin")
    p.add_argument("--model")
    p.add_argument(
        "--mode",
        default="auto",
        choices=METHODS + ("auto", "legacy", "bm25", "expand", "full", "graph"),
    )
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--explain", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.action == "demo":
            if a.file:
                p.error("Use plan or ask with a custom input")
            row = dict(
                question="Where does the organizer of Team Mars work?",
                choices=["Lima", "Perth", "Bonn"],
                documents=[
                    "Avery organizes Team Mars.",
                    "Kori works in Perth.",
                    "Avery works in Lima.",
                    "Correction: Noel works in Bonn.",
                ],
            )
        else:
            if not a.file:
                p.error("Supply a request file")
            row = (
                json.load(sys.stdin)
                if a.file == "-"
                else json.loads(Path(a.file).read_text())
            )
        if not isinstance(row, dict):
            p.error("Expected an object")
        q = row["question"]
        choices = row.get("choices", [])
        with ReceiverEngine(
            a.model, memory=Timeline(row.get("documents", [])), context=a.budget, k=a.k
        ) as app:
            if a.action == "plan" or (a.action == "demo" and not a.model):
                r = app.plan(q, choices, mode=a.mode)
            elif a.action == "probe":
                r = app.probe(q, choices, mode=a.mode)
            else:
                r = app.ask(
                    q, choices, mode=a.mode, explain=a.explain, max_tokens=a.max_tokens
                )
        print(json.dumps(r, indent=2, allow_nan=False, ensure_ascii=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OSError,
        ImportError,
        ArithmeticError,
        MemoryError,
    ) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
