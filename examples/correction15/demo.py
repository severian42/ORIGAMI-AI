"""Local MLX walkthrough. Small splits exercise the API, not the full study."""

import argparse
import json
from pathlib import Path

from origami import ReceiverCorrector
from tasks15 import events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument(
        "policy", type=Path, help="New local file for a receiver policy"
    )
    parser.add_argument("--full", action="store_true", help="Fit all 48 + 24 events")
    args = parser.parse_args()
    teach, dev = events("fit"), events("dev")
    if not args.full:
        teach, dev = teach[:4], dev[:3]
    with ReceiverCorrector(args.model) as reader:
        summary = reader.calibrate(teach, dev, save_to=args.policy)
        print("Fit and development rows", summary["rows"])
        print("Paired rule", summary["selection"]["paired"]["pick"])
    # In production code choose a method before serving. This demo compares several.
    with ReceiverCorrector(args.model, policy=args.policy) as reader:
        for q in ("Who compiled the index?", "Which name comes first?"):
            prompt = (
                "T compiled the index.\nV drew the maps.\n"
                + q
                + " Reply with just the letter.\nAnswer:"
            )
            print(prompt)
            for method in ("native", "paired", "guarded", "validity", "invalid_forced"):
                print(json.dumps(reader.answer(prompt, method=method), sort_keys=True))


if __name__ == "__main__":
    main()
