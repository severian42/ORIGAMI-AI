"""Fit a model-specific local threshold file, then inspect a new two-record answer."""

import argparse, json
from pathlib import Path
from origami import RelationalVerifier
from study_data import calibration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("policy", type=Path, help="New private policy path")
    p.add_argument(
        "--full",
        action="store_true",
        help="Use all 480 examples instead of the smoke test",
    )
    args = p.parse_args()
    rows = calibration()
    with RelationalVerifier(args.model) as verifier:
        info = verifier.calibrate(rows if args.full else rows[:60], save_to=args.policy)
        print(json.dumps(info))
    prompt = (
        "A designed the stage lighting.\nB wrote the dialogue.\n"
        "Who was the playwright? Reply with just the letter.\nAnswer:"
    )
    with RelationalVerifier(args.model, policy=args.policy) as verifier:
        print(json.dumps(verifier.answer(prompt), indent=2))
        print(json.dumps(verifier.answer(prompt, apply=True), indent=2))


if __name__ == "__main__":
    main()
