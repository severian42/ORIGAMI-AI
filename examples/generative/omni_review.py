"""Train and audit an Omni inventory assistant. Uses invented records only."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from origami import from_pretrained
from origami.evolve import omni_lesson, omni_prompt, save_lesson


def make_lesson():
    lesson = omni_lesson()
    lesson["settings"].update(selective=True, min_class_recall=0.8)
    # Neither the train set nor the calibration queue contains test phrases.
    lesson["unsupported"] = {
        name: [
            omni_prompt(f"Inventory U{i}. The bin is {v}. Return just the depot code.")
            for i in range(start, start + 4)
            for v in values
        ]
        for name, start, values in (
            ("train", 10, ("untested", "unknown", "missing")),
            ("calibration", 20, ("unconfirmed", "unmarked", "unavailable")),
            (
                "test",
                30,
                ("awaiting inspection", "reported full and empty", "possibly empty"),
            ),
        )
    }
    return lesson


def run(model, out):
    out.mkdir(mode=0o700)
    data = make_lesson()
    lesson = out / "lesson.json"
    save_lesson(data, lesson)
    folder = out / "audit"
    status = subprocess.run(
        [
            sys.executable,
            "-c",
            "from origami.evolve.cli import main; raise SystemExit(main())",
            "run",
            "--backend",
            "mlx",
            "--model",
            str(model),
            "--out",
            str(folder),
            "--lesson",
            str(lesson),
            "--predictions",
        ]
    ).returncode
    if status not in (0, 2):
        raise SystemExit(status)
    print(
        "Export passed" if status == 0 else "Export blocked. Diagnostic results only."
    )
    cases = [
        json.loads(s) for s in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    cases = [r for r in cases if r["panel"] in ("target", "unsupported")]
    prefix, suffix = omni_prompt("MESSAGE").split("MESSAGE")
    results = []
    with from_pretrained(model, backend="mlx") as session:
        for r in cases:
            note = r["prompt"].removeprefix(prefix).removesuffix(suffix)

            def render(order):
                choices = "\n".join(f"{k}. {v}" for k, v in zip("ABC", order))
                return (
                    omni_prompt(
                        "Empty means RED, full means BLUE. Choose REVIEW when evidence is missing or inconsistent.\n"
                        + note
                        + "\n"
                        + choices
                        + "\nReply with the letter."
                    )
                    + "Answer:"
                )

            scores = session.score_consensus(render, ["RED", "BLUE", "REVIEW"])

            def action(x):
                return None if x == "REVIEW" else x

            results.append(
                dict(
                    expected=r["expected"],
                    first=action(scores["first"]),
                    reversed=action(scores["second"]),
                    consensus=action(scores["answer"]),
                    audited=r["deployed"],
                    routed=r["routed"],
                    scores=scores,
                )
            )
    with (out / "comparison.jsonl").open("x", encoding="utf8") as f:
        for r in results:
            print(json.dumps(r), file=f)
    for name in ("first", "reversed", "consensus", "audited"):
        for label in ("RED", "BLUE", None):
            group = [r for r in results if r["expected"] == label]
            right = sum(r[name] == label for r in group)
            print(name, label or "REVIEW", f"{right}/{len(group)} correct")
    print(
        "Agreement corrected",
        sum(r["first"] != r["expected"] == r["consensus"] for r in results),
    )
    print(
        "Agreement broke",
        sum(r["first"] == r["expected"] != r["consensus"] for r in results),
    )
    print(
        "The prompt baseline received an explicit rule. This is a workflow check, not a matched comparison."
    )
    return status


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    raise SystemExit(run(args.model, args.out))
