"""Local decoder example. Load only a trusted local checkpoint, never download it."""

import argparse
from pathlib import Path

from origami import Evolve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("journal", type=Path)
    p.add_argument("--backend", required=True, choices=["hf", "mlx"])
    p.add_argument(
        "--device", default="cpu", help="HF device, for example cpu, mps or cuda"
    )
    p.add_argument(
        "--no-thinking",
        action="store_true",
        help="For templates supporting enable_thinking",
    )
    p.add_argument("--tokens", type=int, default=96)
    a = p.parse_args()
    if not a.model.is_dir() or a.journal.exists() or not 1 <= a.tokens <= 512:
        p.error("Use a local model directory, a new journal and 1–512 output tokens")
    if a.backend == "mlx":
        from mlx_lm import load

        model, tok = load(
            str(a.model.resolve()), tokenizer_config={"trust_remote_code": False}
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            a.model, local_files_only=True, trust_remote_code=False
        )
        model = (
            AutoModelForCausalLM.from_pretrained(
                a.model, local_files_only=True, trust_remote_code=False, dtype="auto"
            )
            .to(a.device)
            .eval()
        )

    rows = [
        {
            "id": "parcel",
            "request": "Send 4 amber lanterns.",
            "expected": {"item": "amber lantern", "count": 4},
        },
        {
            "id": "update",
            "request": "Instead of 6, pack 2 blue pens.",
            "expected": {"item": "blue pen", "count": 2},
        },
    ]
    # This example starts a fresh audit only. Pin model and grader revisions
    # in your own scope before retaining or reopening practice sessions.
    session = Evolve.task(a.journal, scope=f"order-audit/{a.backend}/v1")
    generate = session.generator(
        model,
        tok,
        backend=a.backend,
        max_tokens=a.tokens,
        prompt=lambda x, c: "Return only one JSON object. Use fields item (singular string) and count (integer). Order: "
        + x,
        chat_options={"enable_thinking": False} if a.no_thinking else {},
    )
    result = session.run(
        rows,
        generate=generate,
        request="request",
        target="expected",
        decode="json_fenced",
        audit=True,
        token_limit=a.tokens,
        total_tokens=2 * a.tokens,
    )
    for row in result["results"]:
        print(row["key"], row["status"], row["diagnosis"], row.get("error", ""))
    print("Passed", result["passed"], "of", len(rows))
    print(result["totals"])
    if not result["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
