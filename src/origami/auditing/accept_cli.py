"""Test factual changes and nuisance invariance on a frozen model or re-score offline."""

import argparse
import json
from pathlib import Path

from .acceptance import AcceptanceSuite
from ..portable.runtime import autonomous


def example():
    def case(key, log, expected, protected=False):
        return dict(
            id=key,
            question="The last completed switch sets the live region. Log in time order. "
            + log
            + " Which region is live?",
            expected=expected,
            protected=protected,
        )

    return AcceptanceSuite(
        choices=["East", "West"],
        cases=[
            case("planned", "Completed East. Planned West.", "East"),
            case("switched", "Completed East. Completed West.", "West"),
            case("renamed", "Completed East. Planned West. Ticket renamed.", "East"),
            case("control", "Completed West.", "West", True),
        ],
        pairs=[["change", "planned", "switched"], ["preserve", "planned", "renamed"]],
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="origami accept",
        description=__doc__,
        epilog="Exit 0 for pass, 1 for unmet requirements, 2 for invalid or incomplete checks.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("init", help="Write a starter JSON contract")
    f.add_argument("suite", type=Path)
    for action, desc in [
        ("run", "Test all cyclic starts"),
        ("check", "Re-score an existing JSON report against a contract offline"),
    ]:
        f = sub.add_parser(action, help=desc)
        if action == "run":
            f.add_argument("model")
            f.add_argument(
                "--device",
                choices=("auto", "cpu", "mps", "cuda"),
                default="auto",
                help="HF device. Use auto for MLX or text backends.",
            )
            f.add_argument(
                "--backend",
                choices=("auto", "hf", "mlx", "text-hf", "text-mlx"),
                default="auto",
            )
        f.add_argument("suite", type=Path)
        if action == "run":
            f.add_argument("--out", type=Path, required=True)
        else:
            f.add_argument("report", type=Path)
        f.add_argument("--html", type=Path)
    a = p.parse_args(argv)
    try:
        if a.command == "init":
            example().save(a.suite)
            return 0
        suite = AcceptanceSuite.load(a.suite)
        for path in (a.html, getattr(a, "out", None)):
            if path is not None and (
                path.exists() or path.is_symlink() or not path.parent.is_dir()
            ):
                p.error("Use new output files in an existing directory")
        if a.command == "check":
            report = suite.verify(a.report)
        else:
            if a.html and a.out.resolve() == a.html.resolve():
                p.error("Choose distinct JSON and HTML paths")
            if a.backend.startswith("text-"):
                if a.device != "auto":
                    p.error("Text backends require the default device")
                from ..portable.text_agent import text_agent

                context = text_agent(a.model, backend=a.backend)
            else:
                context = autonomous(a.model, backend=a.backend, device=a.device)
            with context as model:
                report = suite.run(model)
            report.save(a.out)
        if a.html:
            report.visualize(a.html)
        summary = report.inspect()
        failures = [
            (x["id"], x["start"]) for x in summary.pop("rows") if not x["passed"]
        ]
        print(
            json.dumps(
                dict(summary, failures=failures, contract_sha256=suite.digest),
                indent=2,
                allow_nan=False,
            )
        )
        return 0 if summary["passed"] else 1
    except (
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        ImportError,
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        MemoryError,
    ) as exc:
        p.exit(2, f"Acceptance check stopped. {exc}\n")
