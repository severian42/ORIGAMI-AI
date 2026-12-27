"""Fresh evaluation process for Forge. Outputs describe the actual approved routes."""

from pathlib import Path
import argparse
import json
import time

from origami import LearningRuntime
from course import RULES, STATES, measure, render, lesson


def external(attribute):
    """Eight paired arrangements including synonyms absent from teaching."""
    forms = RULES[attribute]
    for i in range(8):
        for j, y in enumerate(STATES):
            a = forms[(2 * i) % 8 + j]
            b = forms[(2 * i) % 8 + 1 - j]
            name = f"src{i}.md"
            text = [
                f"{name} needs this change. Please {a}.",
                f"For our tracked {name}, we decided to {a}.",
                f"On {name} I changed my mind. Instead of {b}, {a}.",
                f"My decision for {name} is to {a}.",
                f"New policy for {name} is to {a}. The old one was to {b}.",
                f"Discard the proposal to {b}. For {name} please {a}.",
                f"Please {a} for {name}. Don't copy the other project's choice to {b}.",
                f"Release notes mention {b}. For {name}, the final choice is to {a}.",
            ][i]
            yield render(attribute, text), y


def audit(model, directory, backend):
    start = time.perf_counter()
    runtime = LearningRuntime(model, directory=directory, backend=backend)
    view = runtime.report()
    data = {}
    if len(view["lessons"]) != len(RULES):
        raise ValueError("Finish all eight skills")
    with runtime.serve() as ask:
        base_watch = [f"Item: 23\nCopy: 23\nItem: {i}\nCopy:" for i in range(80, 96)]
        baseline = ask(None, base_watch)
        for name in RULES:
            prompts, targets = zip(*external(name))
            active = name in view["active"]
            if active:
                answers = ask(name, list(prompts))
                stress = ask(name, base_watch)
                lost = sum(
                    x == str(i) and x != y
                    for i, (x, y) in enumerate(zip(baseline, stress), 80)
                )
            else:
                answers = [None] * len(targets)
                lost = 0
            flags = [
                v in STATES and measure(name, v) == (y, "unspecified")
                for v, y in zip(answers, targets, strict=True)
            ]
            data[name] = dict(
                active=active,
                outputs=answers,
                flags=flags,
                wrong=sum(v is not None and not ok for v, ok in zip(answers, flags)),
                pairs=sum(a and b for a, b in zip(flags[::2], flags[1::2])),
                forced_lost=lost,
            )
        # Reverse traversal tests switch state on mounted adapters.
        for name in reversed(view["active"]):
            again = ask(name, [q for q, _ in external(name)])
            if again != data[name]["outputs"]:
                raise RuntimeError("Unstable routing")
        final = ask(None, base_watch)
        if final != baseline:
            raise RuntimeError("Base changed")
    return dict(
        skills=data, baseline=baseline, after=final, elapsed=time.perf_counter() - start
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", default="auto")
    p.add_argument(
        "--reverse", action="store_true", help="Replay the reverse seed-173 course"
    )
    args = p.parse_args()
    report = audit(args.model, args.directory, args.backend)
    course = lesson(173 if args.reverse else 41, args.reverse)
    runtime = LearningRuntime(
        args.model, directory=args.directory, backend=args.backend
    )
    report["retention"] = runtime.recheck(course)
    if set(report["retention"]) != {
        k for k, v in report["skills"].items() if v["active"]
    }:
        raise ValueError("An active skill was not replayed")
    payload = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
