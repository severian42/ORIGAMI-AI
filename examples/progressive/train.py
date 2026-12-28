"""Resume or train one arm in a fresh, private run directory."""

import argparse, json, time, shutil, hashlib
from pathlib import Path
from course import bind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("arm", choices=("pilot", "evolve", "reset", "supervised"))
    parser.add_argument("--backend", default="mlx", choices=("mlx", "hf"))
    a = parser.parse_args()
    t = time.monotonic()
    if shutil.disk_usage(a.study).free < 3 * 1024**3:
        raise OSError("Insufficient working space")
    expected = json.loads((a.study / "inputs.json").read_text())
    if (
        hashlib.sha256((a.study / "course.json").read_bytes()).hexdigest()
        != expected["course.json"]
    ):
        raise ValueError("Training data changed")
    model, course, strategy = bind(
        a.model, a.study, a.arm, a.backend, pilot=a.arm == "pilot"
    )
    if a.arm == "pilot":
        print("inspection", model.inspect(course, strategy=strategy), flush=True)

    def progress(r):
        print(
            a.arm,
            r["skill"],
            r["method"],
            r["before"],
            r["after"],
            r["complete_pairs"],
            r["reasons"],
            round(r["seconds"], 2),
            flush=True,
        )

    result = model.evolve(course, strategy=strategy, progress=progress)
    checked = result.verify()
    replayed = result.verify(replay=True)
    report = result.report()
    report.update(verified=checked, replayed=replayed, elapsed=time.monotonic() - t)
    if a.backend == "mlx":
        import mlx.core as mx

        report["peak_gpu_bytes"] = mx.get_peak_memory()
    with (a.study / (a.arm + ".json")).open("x") as f:
        json.dump(report, f, indent=2)
    print(a.arm, "replayed", replayed, "time", report["elapsed"], flush=True)


if __name__ == "__main__":
    main()
