"""Build an offline paired alert lesson with a separate unsupported panel."""

import argparse
from origami.evolve import review_lesson, save_lesson


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--weight", type=float, default=0.5)
    args = parser.parse_args()
    save_lesson(review_lesson(args.weight), args.output)
