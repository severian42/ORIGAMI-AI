"""Run, resume post-training stages, or render the public aggregate offline."""

import argparse
from pathlib import Path
import json
from origami import benchmark as lab


def run(root, out, *, backend, mode, download=False):
    if mode == "resume":
        cfg = json.loads((out / "panel.json").read_text(encoding="utf-8"))
        if not (out / "trained.json").exists():
            raise ValueError(
                "Interrupted training. Keep the partial run and use a fresh output path."
            )
        if cfg["backend"] != backend:
            raise ValueError("Resume on the original backend")
    elif out.exists():
        raise FileExistsError(
            "Use a new output directory or resume a completed training stage"
        )
    lab.prepare_panel(root, download=download)
    if mode != "smoke":
        lab.prepare_science(root, download=download)
    if mode != "resume":
        lab.train_panel(root, out, backend=backend, smoke=mode == "smoke")
    if not (out / "decisions.json").exists():
        lab.compile_panel(root, out)
    if json.loads((out / "panel.json").read_text())["smoke"]:
        print("Training and receiver smoke check only. No validation scores.")
        return
    if not (out / "report.json").exists():
        lab.hidden_panel(root, out)
        lab.score_panel(root, out)
    for name, fn in (
        ("transfer", lab.run_transfer),
        ("steering", lab.steer_panel),
        ("science", lab.run_science),
    ):
        if not (out / (name + ".json")).exists():
            fn(root, out)
    data = lab.summary(out, inputs=root)
    report = out / "dashboard.html"
    if not report.exists():
        lab.dashboard(data, report)
    print(data["mean_accuracy"])
    print("Paired change", data["benchmark"]["primary"]["conventional"])
    print("Report", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "resume", "smoke", "demo"])
    p.add_argument("--backend", choices=["mlx", "torch"])
    p.add_argument(
        "--inputs", type=Path, default=Path.home() / "origami-runs" / "panel-inputs"
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Fresh output folder, or an HTML file for demo",
    )
    p.add_argument(
        "--download",
        action="store_true",
        help="Allow missing pinned inputs to be fetched from the Hub",
    )
    a = p.parse_args()
    if a.mode == "demo":
        if a.download or a.backend:
            p.error("The offline demo needs only --out")
        path = Path(__file__).resolve().parents[2] / "benchmarks" / "panel-40.json"
        print(lab.dashboard(json.loads(path.read_text(encoding="utf-8")), a.out))
        return
    if not a.backend:
        p.error("Choose --backend mlx or --backend torch")
    run(a.inputs, a.out, backend=a.backend, mode=a.mode, download=a.download)


if __name__ == "__main__":
    main()
