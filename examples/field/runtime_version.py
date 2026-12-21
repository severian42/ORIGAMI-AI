"""Check which dependency version a deployment note assigns to the runtime."""

import argparse

import origami

NOTES = (
    "Ash build tools: runner@1.8. Ash runtime tools: runner@2.1.\n"
    "Birch build tools: runner@3.0. Birch runtime tools: runner@3.2."
)
QUESTION = "Which runner does Birch use at runtime?"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local checkpoint or cached alias")
    parser.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    parser.add_argument(
        "--device",
        default="auto",
        help="Use cpu for HF on CPU, or auto for the backend default",
    )
    args = parser.parse_args()
    with origami.autonomous(
        args.checkpoint, backend=args.backend, device=args.device
    ) as bot:
        for label, passage in [
            ("Original", NOTES),
            ("Updated", NOTES.replace("runner@3.2", "runner@3.4")),
            ("Conflict", NOTES + "\nBirch runtime tools: runner@3.4."),
        ]:
            result = bot.read(passage, QUESTION, policy="bound")
            print(label, "· draft", repr(result.draft))
            print("Field check", result.control["reason"])
            if result.control["reason"] != "unique_field" or result.start is None:
                print("Hold for review")
                continue
            quote = passage[result.start : result.end]
            if not quote or quote != result.text:
                raise ValueError("Could not reproduce the citation")
            print("Quoted version", quote, "at", result.start, result.end)


if __name__ == "__main__":
    main()
