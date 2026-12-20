"""Offline CLI for evidence ranking and inference."""

import argparse, json, sys
from pathlib import Path
from .bindings import BindingEngine
from .paths import MODES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="origami-complete")
    parser.add_argument("action", choices=["demo", "plan", "ask"])
    parser.add_argument("file", nargs="?")
    parser.add_argument(
        "--mode",
        default="inverse",
        choices=list(MODES)
        + ["bound_" + m for m in MODES]
        + ["native", "hop", "bm25", "all"],
    )
    parser.add_argument("--model", choices=["smol", "lfm"])
    parser.add_argument("--budget", type=int, default=384)
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--explain", action="store_true")
    a = parser.parse_args(argv)
    try:
        if a.action == "demo":
            if a.file:
                parser.error("Use plan or ask with a file")
            data = dict(
                question="Which spice is in the loaf delivered to the school?",
                choices=["ginger", "nutmeg", "cinnamon", "cardamom"],
                documents=[
                    "The school received the loaf from batch H.",
                    "The hotel received the loaf from batch Q.",
                    "The head baker signed both delivery slips.",
                    "Recipe 41 uses cinnamon as its only spice.",
                    "Batch Q was baked from recipe 93.",
                    "Batch H was baked from recipe 41.",
                    "The only spice in recipe 93 is cardamom.",
                ],
            )
        else:
            if not a.file:
                parser.error("Supply a JSON file or -")
            data = (
                json.load(sys.stdin)
                if a.file == "-"
                else json.loads(Path(a.file).read_text())
            )
        if not isinstance(data, dict):
            parser.error("Expected a JSON object")
        from ..free import Timeline

        with BindingEngine(
            a.model, context=a.budget, k=a.k, memory=Timeline(data["documents"])
        ) as app:
            q = data["question"]
            choices = data.get("choices", [])
            if a.action == "plan" or (a.action == "demo" and not a.model):
                r = app.plan(q, choices, mode=a.mode)
            else:
                r = app.ask(
                    q, choices, mode=a.mode, explain=a.explain, max_tokens=a.max_tokens
                )
        print(json.dumps(r, indent=2, ensure_ascii=False, allow_nan=False))
    except (
        KeyError,
        ValueError,
        TypeError,
        ArithmeticError,
        ImportError,
        RuntimeError,
        OSError,
    ) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
