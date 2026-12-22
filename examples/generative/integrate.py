"""A local queue for a verified Evolve adapter. No network or weight updates."""

import argparse
import json
from pathlib import Path
from origami import EvidenceSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Dense local checkpoint used for Evolve")
    parser.add_argument("run", help="Directory with accepted report and adapter")
    parser.add_argument(
        "examples",
        type=Path,
        help="Private JSON array of [text, label] pairs. Use null for review.",
    )
    parser.add_argument("requests", nargs="+")
    parser.add_argument(
        "--template", default="{text}", help="Evolve prompt with one {text} slot"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--false-cost", type=float, default=1.0)
    args = parser.parse_args()
    if args.examples.stat().st_size > 8_000_000:
        parser.error("Use a calibration file under 8 MB")
    rows = json.loads(args.examples.read_text(encoding="utf8"))
    with EvidenceSession(
        args.model,
        args.run,
        template=args.template.replace("\\n", "\n"),
        device=args.device,
        false_cost=args.false_cost,
        on_error="review",
    ) as session:
        session.fit(rows)
        for index, result in enumerate(session.decide(args.requests)):
            print(json.dumps(dict(index=index, **result.to_dict()), allow_nan=False))
        if session.warning:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
