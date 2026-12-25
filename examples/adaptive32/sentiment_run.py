"""Audit a local Qwen3 on SST-2 using the three production gates and complete answers."""

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "invariant"))
from lesson import sentiment

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument(
        "prepared", type=Path, help="Data prepared by examples/invariant/data.py"
    )
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    args = p.parse_args()
    task = sentiment(args.prepared)
    result = task.adapt(
        args.model,
        out=args.out,
        backend=args.backend,
        rates=[0.00012],
        settings=dict(batch=16, steps=16, rounds=1, depth=2),
    )
    print(json.dumps(task.verify_adaptation(args.out), indent=2))
    print(
        "Export",
        args.out / "final" / "skill.safetensors" if result["accepted"] else "none",
    )
