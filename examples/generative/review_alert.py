"""Example application contract for the synthetic alert lesson. Never dispatch."""

import argparse
from pathlib import Path

from origami.evolve import load_verified


def propose(model, number, previous, current):
    """Explicit application policy around a selective adapter."""
    if (
        type(number) is not int
        or not 0 <= number <= 9999
        or previous not in ("HIGH", "LOW")
        or current not in ("HIGH", "LOW")
    ):
        return {"action": "review", "answer": None, "reason": "invalid fields"}
    prompt = f"Alert {number} on mail.\nPrevious severity: {previous}\nSeverity: {current}\nAction:"
    result = model.decide([prompt])[0]
    # When a deterministic answer exists, prefer that rule directly in production.
    expected = {"HIGH": "page now", "LOW": "log only"}[current]
    if result["action"] == "answer" and result["answer"] != expected:
        return {"action": "review", "answer": None, "reason": "conflicting action"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--number", required=True, type=int)
    parser.add_argument("--previous", required=True)
    parser.add_argument("--current", required=True)
    args = parser.parse_args()
    with load_verified(
        args.model, args.folder / "skill.safetensors", args.folder / "report.json"
    ) as model:
        print(propose(model, args.number, args.previous, args.current))
