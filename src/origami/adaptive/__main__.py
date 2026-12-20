"""Offline demonstration and adaptive binary inference."""

import argparse, json, sys
from pathlib import Path
from .engine import AdaptiveInference, profile, inputs, link


def main(argv=None):
    p = argparse.ArgumentParser(prog="origami-adapt")
    p.add_argument("action", choices=["demo", "plan", "solve"])
    p.add_argument("file", nargs="?")
    p.add_argument("--model", choices=["smol", "lfm"])
    p.add_argument(
        "--policy",
        choices=[
            "orig",
            "basic",
            "confidence",
            "heuristic",
            "direct_confidence",
            "entity_confidence",
        ],
        default="orig",
    )
    p.add_argument("--budget", type=int, default=384)
    p.add_argument("--max-followups", type=int)
    p.add_argument("--explain", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.action == "demo":
            if a.file:
                p.error("Use plan or solve for a custom file")
            rows = [
                dict(
                    question="Which badge did the delegate from Clay receive?",
                    documents=[
                        "Alden represents Clay.",
                        "Cory represents Fern.",
                        "Alden reports to Dawn, while Cory reports to Beck.",
                        "The badge issued through Beck is red.",
                        "The badge issued through Dawn is green.",
                    ],
                    choices=["red", "green"],
                )
            ]
        else:
            if not a.file:
                p.error("Supply a JSON file or -")
            x = (
                json.load(sys.stdin)
                if a.file == "-"
                else json.loads(Path(a.file).read_text())
            )
            rows = x if isinstance(x, list) else [x]
        if not rows or not all(isinstance(r, dict) for r in rows):
            p.error("Expected a request or list of requests")
        if a.action == "plan" or (a.action == "demo" and not a.model):
            validated = [inputs(r) for r in rows]
            limit = (
                a.max_followups if a.max_followups is not None else (len(rows) + 1) // 2
            )
            if not 0 <= limit <= len(rows) <= 64:
                p.error("Invalid follow-up budget or list length")
            result = dict(
                anchors=[
                    link(r["question"], r["documents"], r["choices"]) for r in validated
                ],
                fronts={
                    name: profile(name, a.policy)["front"]
                    for name in ([a.model] if a.model else ["smol", "lfm"])
                },
                maximum_views=2 * (len(rows) + limit),
                model_calls=0,
            )
        else:
            if not a.model:
                p.error("Select a frozen model")
            with AdaptiveInference(a.model, policy=a.policy, context=a.budget) as app:
                result = app.solve_many(
                    rows, max_followups=a.max_followups, explain=a.explain
                )
        print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        MemoryError,
        ArithmeticError,
        ImportError,
        OSError,
    ) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
