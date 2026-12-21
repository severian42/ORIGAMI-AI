"""Explain a disputed ticket on a local model. Write a private audit in a new folder."""

import argparse
import json
from pathlib import Path

import origami


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local checkpoint or cached alias")
    parser.add_argument("output", type=Path, help="New, private output directory")
    parser.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    parser.add_argument(
        "--device",
        default="auto",
        help="Use cpu for HF on CPU, or auto for the backend default",
    )
    args = parser.parse_args()
    contract = json.loads(Path(__file__).with_name("refunds.json").read_text("utf-8"))
    case = next(c for c in contract["cases"] if c["id"] == "other-ticket")
    args.output.mkdir(mode=0o700, exist_ok=False)
    with origami.autonomous(
        args.checkpoint, backend=args.backend, device=args.device
    ) as bot:
        result = bot.audit(case["question"], list(reversed(contract["choices"])))
        stages = result.inspect()
        print(case["question"])
        for label, key in [
            ("Original picks by order", "order_winners"),
            ("Mean over orders", "balanced"),
            ("After calibration", "calibrated"),
            ("Temporary edit alone", "edited_native"),
            ("Proposal", "proposal"),
            ("Final answer", "answer"),
        ]:
            print(f"{label:25} {stages.get(key)}")
        # Only now consult the answer key.
        print("Expected answer", case["expected"])
        print("Evidence level", stages["verification"]["level"])
        result.visualize(args.output / "audit.html")
        result.export_evidence(args.output / "case.evidence")
    saved = origami.load_evidence(args.output / "case.evidence")
    print("Rechecked", saved.verify()["level"])


if __name__ == "__main__":
    main()
