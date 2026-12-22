"""Train the bundled paired example on a local decoder, or inspect its exposure report."""

import argparse
import json
from pathlib import Path

from origami import Evolve, EvolveConfig
from origami.evolve import starter, validate_report


def inspect(report):
    validate_report(report)
    for item in report["rounds"]:
        info = item["training"]["rehearsal"]
        print(
            f"Round {item['round']} · {info['eligible_pairs']} complete verified pairs · "
            f"{info['archive_rows']} practice rows from {info['distinct_rows']} prompts · "
            f"{info['returned_pairs']} pair slots returned to lessons · "
            f"peak reuse {info['peak_reuse']}"
        )
    print("Audit passed" if report["accepted"] else report["reasons"])


def run(model, dest, device):
    data = starter()
    config = EvolveConfig(**dict(data["settings"], rehearsal="adaptive", project=True))
    practice = data["discover"]
    keys = {r["prompt"]: r["answer"].strip() for r in practice + data["lessons"]}
    dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    with Evolve(model, config=config, device=device) as trainer:
        trainer.fit(
            [r["prompt"] for r in practice],
            data["validation"],
            discovery_pairs=[r["pair"] for r in practice],
            anchors=data["anchors"],
            verify=lambda prompt, answer: keys.get(prompt) == answer,
            calibration=data["calibration"],
            scaffold=data.get("scaffold", ""),
            lessons=data["lessons"],
        )
        report = trainer.audit(data["test"])
        trainer.save_report(dest / "report.json")
        inspect(report)
        if not report["accepted"]:
            return 2
        trainer.export(dest / "skill.safetensors")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--model", help="Local dense model directory")
    choices.add_argument("--report", type=Path, help="Inspect a paired rehearsal report")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path("origami-runs/rehearsal"))
    args = parser.parse_args()
    if args.report:
        d = json.loads(args.report.read_text(encoding="utf8"))
        if d["settings"].get("rehearsal", "legacy") == "legacy":
            parser.error("This run did not record rehearsal exposure")
        inspect(d)
    else:
        raise SystemExit(run(args.model, args.out, args.device))
