"""Forge, a proposal-only local Git attributes assistant. Never edit a project."""

from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path

from course import RULES, STATES, lesson, measure, render, rule
from origami import LearningRuntime


def propose(ask, active, attribute, filename, request):
    if attribute not in RULES:
        raise ValueError("Unknown attribute")
    rule(filename, attribute, "set")
    if not request.strip():
        raise ValueError("Describe the desired change")
    if attribute not in active:
        return dict(status="defer", reason="No approved skill for this attribute")
    answer = ask(attribute, [render(attribute, request)])[0]
    if answer not in STATES:
        return dict(status="defer", reason="Invalid or missing answer")
    return describe(filename, attribute, answer)


def describe(filename, attribute, answer):
    actual, other = measure(attribute, answer)
    if (actual, other) != (answer, "unspecified"):
        raise RuntimeError("Git did not reproduce the expected isolated effect")
    return dict(
        status="draft",
        line=rule(filename, attribute, answer),
        reference_git_state=actual,
        other_file=other,
        caution="Check intent and other patterns in your repository before use.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "hf"])
    parser.add_argument(
        "--history",
        choices=["reset", "weights", "experience", "both"],
        default="reset",
        help="Optional transfer for inspect and teach. Reuse the original setting on resume.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("teach")
    sub.add_parser("chat")
    sub.add_parser("verify")
    sub.add_parser("inspect")
    ask = sub.add_parser("ask")
    ask.add_argument("attribute", choices=RULES)
    ask.add_argument("file")
    ask.add_argument("request")
    ask.add_argument(
        "--expect",
        choices=STATES,
        help="Independently known desired attribute state for checked review",
    )
    a = parser.parse_args()
    runtime = LearningRuntime(
        a.model, directory=a.run, backend=a.backend, history=a.history
    )

    def show(obj):
        print(json.dumps(obj, indent=2), flush=True)

    try:
        if a.command == "inspect":
            show(runtime.inspect(lesson()))
            return
        if a.command == "teach":
            course = lesson()
            report = runtime.learn(course, progress=show)
            runtime.verify(course)
            show(dict(active=list(report["active"])))
            return
        if a.command == "verify":
            show(dict(verified=runtime.verify(lesson())))
            return
        active = runtime.report()["active"]
        if a.command == "ask" and a.expect:
            rule(a.file, a.attribute, "set")
            if not a.request.strip():
                raise ValueError("Supply a request")
            # Only the local user has access to this disposable training fixture.
            result = runtime.review(
                lesson(),
                a.attribute,
                render(a.attribute, a.request),
                authorize=lambda stage, name: True,
                verify=lambda q, y: y in STATES
                and measure(a.attribute, y) == (a.expect, "unspecified"),
            )
            if result["answer"] is not None:
                result["line"] = rule(a.file, a.attribute, result["answer"])
            show(result)
            return
        with runtime.serve() as route:
            if a.command == "ask":
                show(propose(route, active, a.attribute, a.file, a.request))
                return
            print("Forge • Local drafts only. Type /quit to exit.")
            print("Approved skills", ", ".join(active) or "none")
            print("Example   diff notes.md show the patch for this file")
            while True:
                try:
                    line = input("forge > ").strip()
                    if line == "/quit":
                        break
                    if line == "/skills":
                        print(", ".join(active) or "none")
                        continue
                    key, file, request = line.split(maxsplit=2)
                    show(propose(route, active, key, file, request))
                except (ValueError, KeyError) as exc:
                    print(str(exc))
                except (EOFError, KeyboardInterrupt):
                    break
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
