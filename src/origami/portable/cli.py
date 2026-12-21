"""Local model commands. The library keeps network access opt-in."""

import argparse
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
import json
from .backend import ALIASES, HF_FAMILIES
from .direction import Transform
from .session import from_pretrained


def main(argv=None):
    app = argparse.ArgumentParser(
        prog="origami model",
        description="Operate on frozen local models. Only --download allows a remote HF fetch.",
    )
    sub = app.add_subparsers(dest="op", required=True)
    sub.add_parser(
        "list", help="Show backends, families and aliases without loading weights"
    )
    discover = sub.add_parser(
        "discover", help="Find local checkpoint candidates without loading weights"
    )
    discover.add_argument(
        "root", nargs="?", help="Optional checkpoint or parent folder"
    )
    for op, help in [
        ("chat", "Private, stateful chat from stdin, one message per line"),
        ("info", "Check a model and show its dimensions"),
        ("measure", "Compare two prompts"),
        ("learn", "Save an edit from a JSON file of pairs"),
        ("rank", "Score candidate changes"),
        ("audit", "Verify repeat and restore"),
        ("generate", "Greedy continuation"),
    ]:
        q = sub.add_parser(op, help=help)
        q.add_argument("model", help="Local directory, alias or Hugging Face ID")
        q.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
        q.add_argument(
            "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
        )
        q.add_argument("--download", action="store_true")
        q.add_argument("--revision")
        if op == "learn":
            q.add_argument("examples", type=Path)
            q.add_argument("output", type=Path)
        if op in ("generate", "measure", "audit", "rank"):
            q.add_argument("prompt")
        if op == "measure":
            q.add_argument("other")
        if op == "rank":
            q.add_argument("candidates", nargs="+")
        if op in ("audit", "generate", "rank"):
            q.add_argument("--relation", type=Path, required=op == "audit")
        if op in ("audit", "generate"):
            q.add_argument("--strength", type=float, default=0.25)
        if op == "chat":
            q.add_argument("--trace", action="store_true")
            q.add_argument("--steer", action="store_true")
            q.add_argument("--no-cache", action="store_true")
            q.add_argument("--rerank", action="store_true")
        if op in ("generate", "chat"):
            q.add_argument("--max-new-tokens", type=int, default=32)
    a = app.parse_args(argv)
    if a.op == "discover":
        from .discovery import discover_models

        try:
            print(json.dumps(discover_models(a.root), indent=2))
        except (OSError, ValueError) as exc:
            app.error(str(exc))
        return
    if a.op == "list":
        print(
            json.dumps(
                dict(
                    hf=ALIASES,
                    hf_families=HF_FAMILIES,
                    mlx={
                        "smollm2-135m": "SmolLM2-135M",
                        "smollm2": "SmolLM2-360M",
                        "smol": "SmolLM3-3B",
                        "lfm": "LFM3-1.7B MLX 8bit",
                    },
                    installed={
                        m: find_spec(m) is not None
                        for m in ["torch", "transformers", "mlx", "mlx_lm"]
                    },
                ),
                indent=2,
            )
        )
        return
    try:
        relation = Transform.load(a.relation) if getattr(a, "relation", None) else None
        if a.op == "learn":
            if a.output.exists():
                raise FileExistsError(f"Choose a new path. File exists at {a.output}")
            if a.examples.stat().st_size > 2**20:
                raise ValueError("Examples must fit in 1 MiB")
            doc = json.loads(a.examples.read_text(encoding="utf8"))
            if (
                type(doc) != dict
                or "pairs" not in doc
                or doc.keys() - {"pairs", "protect"}
            ):
                raise ValueError(
                    "Expected an object containing pairs and optional protect"
                )
        import sys

        print(
            "Checking checkpoint files and loading frozen weights…",
            file=sys.stderr,
            flush=True,
        )
        with from_pretrained(
            a.model,
            backend=a.backend,
            device=a.device,
            download=a.download,
            revision=a.revision,
        ) as m:
            if a.op == "chat":
                import sys
                from .runtime import Runtime

                with Runtime(
                    m,
                    cache_bytes=0 if a.no_cache else 64 << 20,
                    steer=a.steer,
                    geometry=a.rerank,
                ) as chat:
                    for line in sys.stdin:
                        line = line.strip()
                        if not line:
                            continue
                        if line == "/quit":
                            break
                        if line == "/reset":
                            chat.clear()
                            continue
                        response = chat.reply(line, max_new_tokens=a.max_new_tokens)
                        print(
                            (
                                json.dumps(
                                    asdict(response),
                                    ensure_ascii=False,
                                    allow_nan=False,
                                )
                                if a.trace
                                else response.text
                            ),
                            flush=True,
                        )
                return
            if a.op == "info":
                result = m.info
            if a.op == "learn":
                r = m.learn(doc["pairs"], protect=doc.get("protect", ()))
                r.save(a.output)
                result = dict(
                    examples=r.examples,
                    unique_examples=r.unique_examples,
                    protected=r.protected,
                    unique_protected=r.unique_protected,
                    coherence=r.coherence,
                )
            if a.op == "measure":
                result = m.measure(a.prompt, a.other)
            if a.op == "generate":
                result = m.generate(
                    a.prompt,
                    relation=relation,
                    strength=a.strength,
                    max_new_tokens=a.max_new_tokens,
                )
            if a.op == "rank":
                result = asdict(m.rank(a.prompt, a.candidates, relation=relation))
            if a.op == "audit":
                result = m.audit(a.prompt, relation, strength=a.strength)
            print(
                json.dumps(
                    dict(result=result, work=m.work), indent=2, ensure_ascii=False
                )
            )
            if (
                a.op == "audit" and not (result["restored"] and result["repeatable"])
            ) or (a.op == "rank" and result["answer"] is None):
                return 3
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        ArithmeticError,
        ImportError,
        MemoryError,
    ) as exc:
        app.error(str(exc))
