"""Offline sensitivity and control. Use --classifier for a cached NLI model."""

import argparse
import json

from origami import from_classifier, from_pretrained


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--classifier", action="store_true")
    p.add_argument("--model", help="Local folder or cached model ID")
    p.add_argument("--backend", choices=["hf", "mlx", "auto"], default="auto")
    args = p.parse_args()
    if args.classifier:
        name = args.model or "cross-encoder/nli-deberta-v3-base"
        with from_classifier(name) as m:
            source = ("The meeting is cancelled.", "The meeting will take place.")
            donor = (source[0], "The meeting is cancelled.")
            r = m.sensitivity(source, donor, target="entailment")
    else:
        with from_pretrained(args.model or "smollm2", backend=args.backend) as m:
            d = m.learn(
                [
                    ("The dogs", "The dog"),
                    ("The houses", "The house"),
                    ("The books", "The book"),
                ]
            )
            r = m.sensitivity(
                "The cats",
                "The cat",
                choices=(" are", " is"),
                target=" is",
                relation=d,
                verify_on="The cars",
                protect=["The bird"],
            )
    print(json.dumps(r.inspect(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
