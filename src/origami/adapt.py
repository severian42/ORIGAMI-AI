"""Local experimental CLI for checkpointed four-source training."""

from pathlib import Path
import json
from .continuous import Session
from .online import advance


def register(commands):
    parser = commands.add_parser(
        "adapt", help="Continue one four-source LoRA training run"
    )
    for name in ("model", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--resume", type=Path, help="Session checkpoint from an earlier run"
    )
    parser.add_argument(
        "--policy",
        choices=[
            "balanced",
            "proportional",
            "additive",
            "pair",
            "weak",
            "generic",
            "explore",
        ],
        default="balanced",
    )
    parser.add_argument(
        "--windows", type=int, default=24, help="Additional windows to train"
    )
    parser.add_argument(
        "--window", type=int, default=3, help="Updates per window, batch size 8"
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument(
        "--fast-probe",
        action="store_true",
        help="Measure label NLL only for small Llama single-token tasks",
    )
    parser.add_argument("--eval-batch", type=int, default=8)


def run(args):
    from .llm import LanguageTask

    if min(args.windows, args.window, args.threads) < 1:
        raise ValueError("Use positive window count, window size and thread count")
    task = LanguageTask(
        args.model,
        args.data,
        seed=args.seed,
        device=args.device,
        rank=args.rank,
        lr=args.lr,
        layers=args.layers,
        max_length=args.max_length,
        eval_batch=args.eval_batch,
        include_test=False,
    )
    if len(task.sources) != 4:
        raise ValueError("The pilot currently supports exactly four sources")
    s = Session(task, args.seed, fast_probe=args.fast_probe)
    if args.resume:
        s.resume(args.resume)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "trace.jsonl").open("x") as stream:

        def record(row):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()

        record(
            dict(
                event="start",
                initial_step=s.step,
                fast_probe=args.fast_probe,
                identity=s.key,
                seed=s.seed,
                policy=args.policy,
                source_order=task.sources,
                skill_order=task.skills,
                device=task.device,
            )
        )
        for _ in range(args.windows):
            row = advance(s, args.policy, args.window, record=record)
            s.save(args.out / "session.pt")
            print(
                f"Step {s.step} | counts {row['counts']} | mean probe label NLL {sum(row['after']['label'])/len(task.skills):.5f}",
                flush=True,
            )
    task.save(args.out / "model")
