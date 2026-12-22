"""A local Evolve integration. Use a new folder for each attempt."""

import argparse
import json
from pathlib import Path

from origami import Evolve, EvolveConfig
from origami.evolve import starter, validate


def exact_verifier(lesson):
    # Discovery and teaching answers only. Never consult validation or test labels.
    keys = {
        row["prompt"]: row["answer"].strip()
        for role in ("discover", "lessons")
        for row in lesson[role]
    }
    return lambda prompt, text: keys.get(prompt) == text


def train_skill(model, lesson, out, *, verify=None, device="auto", progress=None):
    validate(lesson)
    cfg = EvolveConfig(**lesson["settings"])
    dest = Path(out)
    if dest.exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    questions = [row["prompt"] for row in lesson["discover"]]
    ids = [row.get("pair") for row in lesson["discover"]]
    outside = lesson.get("unsupported", {})
    inputs = dict(
        questions=questions,
        discovery_pairs=ids if all(ids) else None,
        anchors=lesson["anchors"],
        lessons=lesson["lessons"],
        calibration=lesson["calibration"],
        validation=lesson["validation"],
        scaffold=lesson.get("scaffold", ""),
        unsupported=outside.get("train"),
        reject_calibration=outside.get("calibration"),
    )
    with Evolve(model, config=cfg, device=device) as session:
        session.preflight(**inputs, tests=lesson["test"], unsupported_test=outside.get("test"))
        dest.mkdir(mode=0o700, parents=True)
        checker = exact_verifier(lesson) if verify is None else verify
        session.fit(**inputs, verify=checker, progress=progress)
        report = session.audit(lesson["test"], unsupported=outside.get("test"))
        session.save_report(dest / "report.json")
        if report["accepted"]:
            session.export(dest / "skill.safetensors")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Dense local checkpoint or cached Hugging Face ID")
    parser.add_argument("out", type=Path)
    parser.add_argument("--lesson", type=Path, help="Use a prepared JSON lesson as written")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    if args.lesson is None:
        data = starter()
        data["settings"].update(rehearsal="adaptive", step_projection=True)
    else:
        data = json.loads(args.lesson.read_text(encoding="utf-8"))
    result = train_skill(args.model, data, args.out, device=args.device)
    print(json.dumps({k: result[k] for k in ("accepted", "reasons", "audit")}))
    raise SystemExit(0 if result["accepted"] else 2)
