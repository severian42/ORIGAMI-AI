"""Prepare one frozen model and five local readouts, without backbone training."""

import argparse
from pathlib import Path
from origami.benchmark import compile_frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", required=True, choices=["mlx", "torch"])
    p.add_argument("--size", default="360M", choices=["135M", "360M"])
    p.add_argument(
        "--inputs", type=Path, default=Path.home() / "origami-runs" / "panel-inputs"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    run = compile_frozen(
        a.inputs, a.out, backend=a.backend, download=a.download, size=a.size
    )
    print("Checkpoint", a.inputs / run["model"])
    for task, row in run["scores"].items():
        print(a.out / (task + ".npz"), row["policy"])
    print("Seconds after input verification", round(run["seconds"], 1))


if __name__ == "__main__":
    main()
