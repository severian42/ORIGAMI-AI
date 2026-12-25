"""Run the first seed directly on its frozen observations. No training arrays are opened."""

from lock36 import load, read, panel, ReceiverPolicy, ReceiverFrame
from trial36 import config, Evolve, memory, features, starter
from panel36 import write, SEEDS
from pathlib import Path
import argparse, time, numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("smol")
    p.add_argument("root", type=Path)
    args = p.parse_args()
    seed = SEEDS[0]
    spec = panel(args.root / "cases/sst2", "run")
    rows = spec["train"] + spec["dev"]
    t = time.perf_counter()
    with Evolve(args.smol, backend="mlx", config=config(seed), max_weight_gb=8) as e:
        _, observe, check, meta = features(e, spec)
        check()
        anchors, gold, _ = memory(e, starter()["anchors"])
        verified = anchors(True)
        frame = ReceiverFrame(
            e.fold.identifier(),
            [r["id"] for r in rows],
            [r["y"] for r in rows],
            observe(),
            {f"old-{i}": x == y for i, (x, y) in enumerate(zip(verified, gold))},
        )

        def denied():
            raise RuntimeError("This control must stop without training")
            yield

        decision = ReceiverPolicy(max_updates=64).run(
            frame, calibration_size=64, inverse=[1, 0], trials=denied()
        )
    elapsed = time.perf_counter() - t
    ref = load(args.root)["s3"]["sst2"][str(seed)]["policies"]["early"]["receipt"]
    if decision != ref or decision["updates_spent"] != 0:
        raise ValueError("Did not replicate the early exit")
    write(args.root / "live.json", dict(decision=decision, seconds=elapsed))
    print(decision["choice"], elapsed)
