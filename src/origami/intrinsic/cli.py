"""Local-only JSON CLI. Never fetch weights or log input sentences."""

import argparse, json, sys
from dataclasses import asdict
from pathlib import Path
from .control import Budget, Question
from .session import RelationalEngine
from .records import RelationMemory
from .offline import demo, Profile


def run(a):
    if a.command == "demo":
        return demo()
    if a.command == "profiles":
        import os
        from .packs import DIGESTS

        if not os.getenv("ORIGAMI_PROFILE_DIR"):
            return {
                k: dict(
                    status="optional pack not installed",
                    sha256=DIGESTS[k + "_continuous.npz"],
                )
                for k in ("smol", "lfm")
            }
        return {k: Profile(k).checkpoint for k in ("smol", "lfm")}
    if a.command == "capture":
        if a.output.exists():
            raise FileExistsError(a.output)
        if a.source.stat().st_size > 1048576:
            raise ValueError("Input exceeds 1 MiB")
        pairs = json.loads(a.source.read_text(encoding="utf-8"))
        if type(pairs) != list or not 1 <= len(pairs) <= 256:
            raise ValueError("Expected a list of 1–256 sentence pairs")
        mem = RelationMemory()
        with RelationalEngine(a.model) as e:
            total = 0
            for row in pairs:
                if type(row) != dict or set(row) != {"name", "first", "second"}:
                    raise ValueError("Each pair needs name, first and second")
                meas = e.measure(row["first"], row["second"])
                mem = mem.put(row["name"], meas.relation)
                total += meas.encoder_tokens
            mem.save(a.output)
        return dict(records=len(mem.records), encoder_tokens=total)
    if a.command == "inspect":
        with RelationalEngine(a.model) as e:
            return e.inspect(form=a.form)
    mem = RelationMemory.load(a.memory)
    with RelationalEngine(a.model) as e:
        if a.command == "verify":
            x, y = mem.get(a.left), mem.get(a.right)
            if x is None or y is None:
                raise ValueError("Missing address")
            return e.verify(x, y)
        q = Question(a.left, a.right if a.right is not None else a.cutoff)
        return asdict(
            e.decide(
                mem, q, budget=Budget(attempts=a.attempts, check_text=not a.skip_text)
            )
        )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="origami intrinsic",
        description="CPU demo and RC1 compatibility tools. Live commands require the original local calibration files. See origami model for portable sessions.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="CPU recovery of a planted joint relationship")
    sub.add_parser("profiles", help="Inspect optional calibration availability")
    for op, help_text in [
        ("capture", "Measure and store a JSON list of sentence pairs"),
        ("inspect", "Check the binary receiver and layer interactions"),
        ("decide", "Test if one similarity is greater than another or a cutoff"),
        ("verify", "Audit bounded edits and restoration"),
    ]:
        v = sub.add_parser(op, help=help_text)
        v.add_argument(
            "--model", default="smol", help="smol, lfm or a matching local path"
        )
        if op == "capture":
            v.add_argument("source", type=Path)
            v.add_argument("output", type=Path)
        elif op == "inspect":
            v.add_argument("--form", type=int, choices=[0, 1, 2], default=0)
        else:
            v.add_argument("memory", type=Path)
            v.add_argument("left")
            if op == "verify":
                v.add_argument("right")
            else:
                choice = v.add_mutually_exclusive_group(required=True)
                choice.add_argument("--right")
                choice.add_argument("--cutoff", type=int, choices=range(1, 9))
                v.add_argument("--attempts", type=int, choices=range(4), default=3)
                v.add_argument("--skip-text", action="store_true")
    args = p.parse_args(argv)
    try:
        out = run(args)
        print(json.dumps(out, indent=2, allow_nan=False))
        if args.command == "decide" and out["answer"] is None:
            raise SystemExit(3)
        if args.command == "inspect" and not out["binary_interface"]["supported"]:
            raise SystemExit(3)
        if args.command == "verify" and not (out["restored"] and out["repeatable"]):
            raise SystemExit(3)
    except ImportError as exc:
        p.error(f"Install the apple extra on Apple Silicon. {exc}")
    except (
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        MemoryError,
        OSError,
    ) as exc:
        p.error(str(exc))
