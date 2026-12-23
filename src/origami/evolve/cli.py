"""Train a local Evolve adapter and inspect the actual deployment decision."""

import argparse
import json
import sys
from importlib.resources import files
from pathlib import Path

from .omni import omni_lesson
from . import Evolve, EvolveConfig, load_verified
from .lesson import (
    from_source,
    read_json,
    save_lesson,
    starter,
    validate,
    review_lesson,
)
from ..portable.backend import resolve_hf


def summary(report):
    for rnd in report["rounds"]:
        a = rnd.get("training", {}).get("rehearsal")
        if a:
            print(
                f"Round {rnd['round']} · {report['settings']['rehearsal']} · {a['eligible_pairs']} eligible verified pairs · {a['lesson_rows']} lesson rows · {a['archive_rows']} archive draws ({a['distinct_rows']} distinct, peak {a['peak_reuse']} uses per row)"
            )
        metrics = rnd.get("training", {}).get("preservation")
        if metrics:
            print("Training margins", json.dumps(metrics))
        proj = rnd.get("training", {}).get("projection")
        if proj:
            print(
                f"Round {rnd['round']} · contracted {proj['contractions']} steps · peak proposal {proj['peak']:.3%} · evaluated {rnd['relative']:.3%}"
            )
        if rnd.get("proposed_relative", 0) > report["settings"]["max_relative"]:
            print(
                f"Round {rnd['round']} · contracted update {rnd['proposed_relative']:.3%} → {rnd['relative']:.3%} before validation"
            )

    for name in ("audit", "forced"):
        if name not in report:
            continue
        scores = report[name]
        target = scores["target"]
        old = [v for k, v in scores.items() if k != "target"]
        pairs = (
            f"{target['both']}/{target['pairs']} pairs"
            if target["pairs"]
            else "no target pairs"
        )
        title = "Final audit" if name == "audit" else "Forced on"
        print(
            f"{title}    {target['correct']}/{target['n']} correct    {pairs}    "
            f"{sum(x['lost'] for x in old)}/{sum(x['initial'] for x in old)} old answers lost"
        )
    if "unsupported" in report:
        u = report["unsupported"]
        print(
            f"Unsupported · {u['activated']}/{u['n']} switched on · {u['answered']} answered · {u['forced_answers']} forced completions"
        )
    if "classes" in report:
        cs = report["classes"]
        print(
            f"{len(cs)} target classes · lowest recall {min(c['correct'] / c['n'] for c in cs):.1%}"
        )
    print(
        "Export passed"
        if report["accepted"]
        else "Export blocked — " + ", ".join(report["reasons"])
    )


def runner(args):
    root = resolve_hf(args.model, args.download, args.revision)
    omni = (root / "config.json").is_file() and json.loads(
        (root / "config.json").read_text()
    ).get("model_type") == "lfm3_omni"
    if not args.lesson and omni:
        print(
            "LFM3-Omni text tower · using the inventory exercise (evolve init --omni)"
        )
    data = (
        read_json(args.lesson) if args.lesson else omni_lesson() if omni else starter()
    )
    if args.rehearsal is not None:
        data["settings"]["rehearsal"] = args.rehearsal
    if args.project is not None:
        data["settings"]["project"] = args.project
    if args.project:
        data["settings"]["step_projection"] = False
    if args.step_projection is not None:
        data["settings"]["step_projection"] = args.step_projection
        if args.step_projection:
            data["settings"]["project"] = False
    for name in ("interference", "counterfactual"):
        if getattr(args, name, None) is not None:
            data["settings"][name] = getattr(args, name)
    if args.lr is not None:
        data["settings"]["lr"] = args.lr
    counts = validate(data)
    print("Lesson", json.dumps(counts), flush=True)
    if not args.check and args.out.exists():
        raise FileExistsError(f"Use a new output folder. Already exists at {args.out}")
    config = EvolveConfig(**data["settings"])
    expected = {
        r["prompt"]: r["answer"].strip()
        for k in ("discover", "lessons")
        for r in data[k]
    }
    outside = data.get("unsupported", {})

    def progress(event):
        work = event["work"]
        status = f"Round {event['round']}/{config.rounds} · {event['stage']} · {event['elapsed']:.1f}s · {work['candidates']} attempts · {work['updates']} updates"
        if event["stage"] == "validation":
            status += f" · {event['correct']}/{event['n']} · " + (
                "kept"
                if event["promoted"]
                else "rolled back — " + ", ".join(event["reasons"])
            )
        print(status, flush=True)

    ids = [row.get("pair") for row in data["discover"]]
    job = dict(
        discovery_pairs=ids if all(ids) else None,
        unsupported=outside.get("train"),
        reject_calibration=outside.get("calibration"),
        questions=[r["prompt"] for r in data["discover"]],
        lessons=data["lessons"],
        verify=lambda p, x: expected[p] == x,
        anchors=data["anchors"],
        validation=data["validation"],
        scaffold=data.get("scaffold", ""),
        calibration=data["calibration"],
    )
    with Evolve(
        root,
        config=config,
        device=args.device,
        backend=args.backend,
        max_weight_gb=args.max_weight_gb,
    ) as model:
        print(
            f"{model.device} · {model.fold.count:,} adapter parameters · up to {config.steps * config.rounds} updates",
            flush=True,
        )
        model.preflight(
            job["questions"],
            job["validation"],
            anchors=job["anchors"],
            calibration=job["calibration"],
            scaffold=job["scaffold"],
            lessons=job["lessons"],
            tests=data["test"],
            unsupported=job["unsupported"],
            reject_calibration=job["reject_calibration"],
            unsupported_test=outside.get("test"),
            discovery_pairs=job["discovery_pairs"],
        )
        if args.check:
            print("Input and token checks passed. No training or scoring performed.")
            return 0
        args.out.mkdir(parents=True, mode=0o700)
        print(
            "Practicing with verified answers. Testing each round before promotion…",
            flush=True,
        )
        model.fit(**job, progress=progress)
        report = model.audit(
            data["test"], unsupported=outside.get("test"), records=args.predictions
        )
        if args.predictions:
            path = model.save_predictions(args.out / "predictions.jsonl")
            print("Private prompts and answers saved locally", path)
        model.save_report(args.out / "report.json")
        summary(report)
        from ..workbench.app import page

        with (args.out / "index.html").open("x", encoding="utf8") as f:
            f.write(page(evolve_report=report))
        print("Open", args.out / "index.html")
        if not report["accepted"]:
            print("No adapter exported. Keep the original model.")
            return 2
        model.export(args.out / "skill.safetensors")
        print("Verified adapter", args.out / "skill.safetensors")
        return 0


def parser():
    p = argparse.ArgumentParser(
        prog="origami evolve",
        description="Practice with a local language model. Verify before exporting a small adapter.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Read two recorded outcomes offline, without a model")
    init = sub.add_parser("init", help="Write the complete editable incident lesson")
    init.add_argument(
        "--omni",
        action="store_true",
        help="Write the LFM3-Omni text inventory exercise",
    )
    init.add_argument("file", type=Path, nargs="?", default=Path("lesson.json"))
    init.add_argument(
        "--review",
        action="store_true",
        help="Include conflicting histories and separate unsupported panels",
    )
    init.add_argument(
        "--counterfactual",
        type=float,
        default=0.0,
        help="Extra pair contrast weight (default 0)",
    )
    data = sub.add_parser(
        "prepare",
        help="Create a private lesson from JSON(L), CSV, Parquet, a saved Dataset or hf://owner/dataset",
    )
    data.add_argument("source")
    data.add_argument("--out", type=Path, default=Path("lesson.json"))
    data.add_argument("--prompt", default="prompt", help="Source text column")
    data.add_argument("--answer", default="answer", help="Expected answer column")
    data.add_argument(
        "--family", help="Hold out whole semantic families, rounding row counts up"
    )
    data.add_argument("--pair", help="Optional genuine pair ID column")
    data.add_argument(
        "--labels", nargs="+", help="Text names of integer labels in ID order"
    )
    data.add_argument(
        "--template",
        default="{text}",
        help=r"Format one prompt with {text}. Use \n for a line break",
    )
    data.add_argument(
        "--protect",
        type=Path,
        help="Lesson containing your old-skill anchors, validation and test",
    )
    data.add_argument(
        "--limit",
        type=int,
        default=128,
        help="Take the first 48–1024 rows before splitting (default 128)",
    )
    data.add_argument(
        "--teaching-rows",
        type=int,
        default=8,
        help="Supervised rows (default 8, max 256). Trades discovery for teaching. Keep pairs intact.",
    )
    data.add_argument("--seed", type=int, default=42)
    data.add_argument("--split", default="train")
    data.add_argument("--subset", help="Hub dataset configuration")
    train = sub.add_parser(
        "run", help="Train and audit the built-in lesson or your JSON"
    )
    data.add_argument(
        "--unsupported",
        type=Path,
        help="JSON with train, calibration and test lists of fully formatted unsupported prompts",
    )
    data.add_argument(
        "--max-false-activation",
        type=float,
        default=0.0,
        help="Maximum fraction of unsupported prompts routed to adapter",
    )
    data.add_argument(
        "--counterfactual",
        type=float,
        default=0.0,
        help="Extra weight on paired answer contrast, requires --pair",
    )
    data.add_argument("--min-class-recall", type=float, default=0.0)
    train.add_argument("--lesson", type=Path)
    train.add_argument(
        "--interference",
        type=float,
        help="Offset penalty (0–2) for paired single-token swaps, candidates=0",
    )
    train.add_argument(
        "--counterfactual",
        type=float,
        help="Paired signal loss weight (0–2)",
    )
    train.add_argument(
        "--rehearsal",
        choices=["legacy", "uniform", "paired", "adaptive"],
        help="Choose how verified discoveries share a batch with paired lessons",
    )
    train.add_argument(
        "--lr",
        type=float,
        help="Override lesson learning rate for a controlled comparison",
    )
    bounds = train.add_mutually_exclusive_group()
    bounds.add_argument(
        "--step-projection",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Constrain the effective LoRA update after every optimizer step",
    )
    bounds.add_argument(
        "--project",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Contract oversized LoRA proposals before all validation checks",
    )
    train.add_argument(
        "--predictions",
        action="store_true",
        help="Save private per-item answers including forced activation",
    )

    train.add_argument("--out", type=Path, default=Path("origami-runs/first"))
    train.add_argument(
        "--check",
        action="store_true",
        help="Validate the inputs and tokenizer with the model, then stop",
    )
    compare = sub.add_parser(
        "compare",
        help="Compare original and deployed answers with a trusted local report and adapter",
    )
    compare.add_argument("folder", type=Path)
    compare.add_argument(
        "--text", help=r"One prompt. Use \n for a line break or omit to read stdin"
    )
    for cmd in (train, compare):
        cmd.add_argument(
            "--model",
            required=True,
            help="Local safetensors directory, alias or Hugging Face repo ID",
        )
        cmd.add_argument(
            "--device", choices=["cpu", "cuda", "mps", "mlx", "auto"], default="auto"
        )
        cmd.add_argument("--backend", choices=["hf", "mlx", "auto"], default="auto")
        cmd.add_argument("--max-weight-gb", type=float, default=4)
    for cmd in (train, compare, data):
        cmd.add_argument(
            "--download", action="store_true", help="Explicitly allow this Hub read"
        )
        cmd.add_argument("--revision", help="Hub commit, tag or branch")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "demo":
            for title, name in [
                ("Incident alerts", "alerts"),
                ("Inventory orders", "evolve"),
            ]:
                print(title, "· recorded SmolLM2-135M")
                report = json.loads(
                    files("origami.workbench")
                    .joinpath(name + ".json")
                    .read_text("utf8")
                )
                summary(report)
            print("Open origami ui → Training → Evolve to inspect each decision.")
        elif args.command == "init":
            if args.omni and args.review:
                raise ValueError("Select either --omni or --review")
            example = (
                omni_lesson()
                if args.omni
                else review_lesson(args.counterfactual) if args.review else starter()
            )
            if args.counterfactual:
                example["settings"]["counterfactual"] = args.counterfactual
            save_lesson(example, args.file)
            print("Editable lesson", args.file)
        elif args.command == "prepare":
            if args.out.exists():
                raise FileExistsError("Use a new output file")
            opts = vars(args).copy()
            for key in ["out", "command", "source"]:
                opts.pop(key)
            opts["template"] = args.template.replace("\\n", "\n")
            opts["protect"] = read_json(args.protect) if args.protect else None
            negatives = opts.pop("unsupported")
            settings = {
                k: opts.pop(k)
                for k in ("max_false_activation", "counterfactual", "min_class_recall")
            }
            lesson = from_source(args.source, **opts)
            lesson["settings"].update(settings)
            if negatives is not None:
                lesson["unsupported"] = read_json(negatives)
                lesson["settings"]["selective"] = True
            save_lesson(lesson, args.out)
            print(
                f"Teaching {len(lesson['lessons'])} rows, discovery {len(lesson['discover'])} rows. "
                "Use --teaching-rows to adjust this split."
            )
            print("Private lesson", args.out, json.dumps(validate(lesson)))
            if not args.pair:
                print(
                    "No pair column. Target pair checks are disabled. Individual answer checks remain active."
                )
            if not args.protect:
                print(
                    "Bundled synthetic protection examples. Replace these for your task."
                )
        elif args.command == "run":
            return runner(args)
        else:
            d = args.folder
            if not (d / "skill.safetensors").exists():
                raise FileNotFoundError(
                    "No exported adapter. Check the output folder and report decision"
                )
            text = (
                args.text.replace("\\n", "\n")
                if args.text is not None
                else sys.stdin.read(32769)
            )
            root = resolve_hf(args.model, args.download, args.revision)
            with load_verified(
                root,
                d / "skill.safetensors",
                d / "report.json",
                device=args.device,
                backend=args.backend,
                max_weight_gb=args.max_weight_gb,
            ) as m:
                if m.config.selective:
                    print(
                        json.dumps(
                            dict(
                                m.decide([text])[0],
                                original=m.generate([text], original=True)[0],
                            ),
                            ensure_ascii=False,
                        )
                    )
                    return 0
                print(
                    json.dumps(
                        dict(
                            routed=m.route([text])[0],
                            original=m.generate([text], original=True)[0],
                            deployed=m.generate([text])[0],
                        ),
                        ensure_ascii=False,
                    )
                )
        return 0
    except ImportError as exc:
        extra = (
            "data"
            if getattr(exc, "name", "") in ("datasets", "pyarrow")
            else (
                "apple"
                if "[apple]" in str(exc)
                or getattr(args, "backend", None) == "mlx"
                or (getattr(exc, "name", "") or "").split(".")[0]
                in ("mlx", "mlx_lm", "tokenizers")
                else "evolve"
            )
        )
        print(
            f"Install optional support with python -m pip install 'origami-local[{extra}]' ({exc})",
            file=sys.stderr,
        )
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        MemoryError,
        ArithmeticError,
    ) as exc:
        print(f"Evolve stopped. {exc}", file=sys.stderr)
    return 1
