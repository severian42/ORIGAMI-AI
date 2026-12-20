"""Local self-audit runner. No chat history, output files or tool execution."""

import argparse, json, sys
from dataclasses import asdict
from .runtime import autonomous


def _record(bot, question, choices, args):
    result = bot.reflect(
        question, choices, review=not args.no_review, compare=args.compare
    )
    return {"model": bot.info, **asdict(result)}


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Probe a frozen local model and review a short answer."
    )
    p.add_argument("model", help="A supported cached alias or local checkpoint folder")
    p.add_argument("question", nargs="?")
    p.add_argument(
        "--choice",
        action="append",
        help="Repeat for each of 2–4 candidates. Omit for two model drafts.",
    )
    p.add_argument(
        "--batch",
        action="store_true",
        help="Read independent JSON lines with question and optional choices on stdin.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit full evidence including candidates and model work.",
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="Spend five extra prefills on control experiments when editing.",
    )
    p.add_argument(
        "--no-review",
        action="store_true",
        help="Disable model arbitration, retain the numerical controller.",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "hf", "mlx", "text-mlx", "text-hf"),
        default="auto",
    )
    args = p.parse_args(argv)
    if args.batch and (args.question or args.choice):
        p.error("Use either a single question or --batch")
    if not args.batch and not args.question:
        p.error("Supply a question or use --batch")
    if args.choice and not 2 <= len(args.choice) <= 4:
        p.error("Supply 2–4 choices or none")
    try:
        if args.backend.startswith("text-"):
            from .text_agent import text_agent

            context = text_agent(args.model, backend=args.backend)
        else:
            context = autonomous(args.model, backend=args.backend)
        with context as bot:
            if args.batch:
                for i, line in enumerate(sys.stdin, 1):
                    try:
                        row = json.loads(line)
                        if (
                            not isinstance(row, dict)
                            or "question" not in row
                            or set(row) - {"id", "question", "choices"}
                        ):
                            raise ValueError(
                                "Expected question, optional choices and optional id"
                            )
                        value = _record(bot, row["question"], row.get("choices"), args)
                        value["id"] = row.get("id", i)
                    except ValueError as exc:
                        value = {"line": i, "error": str(exc)}
                    print(json.dumps(value, allow_nan=False), flush=True)
                return
            row = _record(bot, args.question, args.choice, args)
            if args.json or args.compare:
                print(json.dumps(row, allow_nan=False, indent=2))
                return
            t = row["trace"]
            print("Draft   ", row["draft"] or "(empty)")
            print("Decision", row["action"], row["answer"] or "(no answer)")
            if t.get("edited"):
                print(
                    f"Layer {t['layer']} | strength {t['strength']:.3f} | final layer movement {t['drift'][-1]:.4f} | original logits restored"
                )
                if "review" in t:
                    print(
                        "Model review",
                        "accepted" if t["review"]["accepted"] else "vetoed",
                        "the revision",
                    )
            else:
                print("Skipped the edit. No distinct usable contrast.")
            w = row["work"]
            print(
                f"{w['prefills']} prefills | {w['prompt_tokens']} input tokens | {w['generated_tokens']} generated tokens"
            )
    except (
        ValueError,
        ImportError,
        OSError,
        ArithmeticError,
        RuntimeError,
        MemoryError,
    ) as exc:
        p.exit(1, f"Self-audit stopped. {exc}\n")


if __name__ == "__main__":
    main()
