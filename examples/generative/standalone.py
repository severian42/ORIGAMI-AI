"""Independent verification. Run without importing ORIGAMI. Never executes model text."""

from pathlib import Path
from collections import defaultdict
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cases import tests


def check(directory, reference, device, output):
    start = time.perf_counter()
    m = (
        AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=torch.float32
        )
        .eval()
        .to(device)
    )
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    doc = json.loads(reference.read_text())
    expected = doc["final_text"] if "final_text" in doc else doc["final"]
    budget = doc["settings"]["tokens"]
    panels = tests()
    if "preservation" in doc:
        from preserve_cases import independent, protection

        for name, rows in independent().items():
            panels[name] += rows
        for name, rows in protection().items():
            panels["protected_" + name] = rows
            expected["protected_" + name] = doc["old_after"][name]
    batches = defaultdict(list)
    for k, rows in panels.items():
        for i, row in enumerate(rows):
            ids = tok.encode(row["prompt"], add_special_tokens=False)
            batches[len(ids)].append((k, i, ids))
    actual = {k: [None] * len(rows) for k, rows in panels.items()}
    with torch.inference_mode():
        for width, items in sorted(batches.items()):
            for pos in range(0, len(items), 32):
                batch = items[pos : pos + 32]
                ids = torch.tensor([r[-1] for r in batch], device=device)
                outputs = m.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=budget,
                    pad_token_id=tok.eos_token_id,
                )
                for (k, i, _), tokens in zip(batch, outputs[:, width:].tolist()):
                    stop = tok.eos_token_id in tokens
                    if stop:
                        tokens = tokens[: tokens.index(tok.eos_token_id)]
                    text = tok.decode(tokens, clean_up_tokenization_spaces=False)
                    if "\n" in text or stop:
                        actual[k][i] = text.split("\n", 1)[0].strip()
    mismatches = {
        k: [
            i
            for i, (a, b) in enumerate(zip(values, expected[k], strict=True))
            if a != b
        ]
        for k, values in actual.items()
    }
    result = dict(
        seconds=time.perf_counter() - start, actual=actual, mismatches=mismatches
    )
    with output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(directory.name, mismatches, flush=True)
    if any(mismatches.values()):
        raise ValueError("Standalone generation differs, inspect saved answers")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("arm", choices=["relational", "distill", "predictive"])
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    check(
        args.study / ("standalone" if args.arm == "predictive" else args.arm),
        args.study / f"42-{args.arm}.json",
        args.device,
        args.study / (args.arm + "-native.json"),
    )
