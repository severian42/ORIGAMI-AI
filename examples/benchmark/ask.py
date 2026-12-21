"""Read one or more unlabeled task records on stdin with an exported local receiver."""

import argparse
import json
import sys
from pathlib import Path

from origami.benchmark import PanelSession


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("receiver", type=Path)
    p.add_argument("--backend", choices=["torch", "mlx"], required=True)
    p.add_argument(
        "--inspect",
        action="store_true",
        help="Read all orders and project the requested answer scores",
    )
    a = p.parse_args()
    with PanelSession(a.model, a.receiver, backend=a.backend) as session:
        for i, line in enumerate(sys.stdin, 1):
            if not line.strip():
                continue
            try:
                answer = session.predict(json.loads(line), inspect=a.inspect)
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                p.error(f"Invalid {session.task} record at line {i}. {e}")
            print(json.dumps(answer, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
