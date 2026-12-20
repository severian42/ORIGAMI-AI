"""Local evidence capture, offline verification and intervention controls."""

import argparse, json
from pathlib import Path
from .storage import load_evidence
from .control import Receiver
from ..portable.runtime import autonomous


def main(argv=None):
    p = argparse.ArgumentParser(prog="origami evidence", description=__doc__)
    group = p.add_subparsers(dest="command", required=True)
    for name in ("run", "control"):
        f = group.add_parser(name)
        f.add_argument("model")
        f.add_argument(
            "--device",
            choices=("auto", "cpu", "mps", "cuda"),
            default="auto",
            help="HF device. Use auto for MLX or text backends.",
        )
        f.add_argument("question")
        f.add_argument("--choice", action="append", required=name == "control")
        f.add_argument(
            "--backend",
            choices=("auto", "hf", "mlx", "text-mlx", "text-hf"),
            default="auto",
        )
        f.add_argument("--html", type=Path)
        if name == "run":
            f.add_argument(
                "--out", type=Path, required=True, help="New private evidence directory"
            )
            f.add_argument("--trace-only", action="store_true")
            f.add_argument("--no-review", action="store_true")
        else:
            f.add_argument("--target", required=True)
            f.add_argument("--verify-on", required=True)
            f.add_argument("--protect", action="append", default=[])
            f.add_argument("--min-gain", type=float, default=0.05)
            f.add_argument("--max-interference", type=float, default=0.10)
    f = group.add_parser("verify")
    f.add_argument("directory", type=Path)
    f.add_argument("--target")
    f = group.add_parser("view")
    f.add_argument("directory", type=Path)
    f.add_argument("--html", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        if hasattr(a, "html") and a.html and a.html.exists():
            p.error("Use a new HTML path")
        if a.command in ("verify", "view"):
            r = load_evidence(a.directory)
            if a.command == "verify":
                print(
                    json.dumps(
                        r.verify(Receiver(a.target) if a.target else None),
                        allow_nan=False,
                        indent=2,
                    )
                )
                return
        else:
            if a.command == "run" and a.out.exists():
                p.error("Use a new evidence directory")
            if a.backend.startswith("text-"):
                if a.device != "auto":
                    p.error("Text backends require the default device")
                from ..portable.text_agent import text_agent

                context = text_agent(a.model, backend=a.backend)
            else:
                context = autonomous(a.model, backend=a.backend, device=a.device)
            with context as bot:
                if a.command == "run":
                    r = bot.reflect(
                        a.question,
                        a.choice,
                        review=not a.no_review,
                        audit=not a.trace_only,
                    )
                    r.export_evidence(a.out)
                else:
                    r = bot.control(
                        a.question,
                        a.choice,
                        Receiver(a.target, a.min_gain, a.max_interference),
                        verify_on=a.verify_on,
                        protect=a.protect,
                    )
        if a.html:
            r.visualize(a.html)
        print(json.dumps(r.inspect(), allow_nan=False, indent=2))
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        RuntimeError,
        ArithmeticError,
        MemoryError,
        ImportError,
        OSError,
    ) as exc:
        p.exit(1, f"Evidence check stopped. {exc}\n")
