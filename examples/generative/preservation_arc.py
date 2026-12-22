"""Secondary transfer check with the library's pinned ARC validation sets, offline."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from origami.benchmark.science import (
    SCIENCE_PINS,
    prepare_science,
    science_rows,
    arc_input,
)


def infer(model, questions, device):
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True).backend_tokenizer
    net = (
        AutoModelForCausalLM.from_pretrained(
            model, local_files_only=True, use_safetensors=True, dtype=torch.float32
        )
        .to(device)
        .eval()
    )
    letters = []
    for c in "ABCDE":
        seq = tok.encode("Answer: " + c, add_special_tokens=False).ids
        assert seq[:-1] == tok.encode("Answer:", add_special_tokens=False).ids
        letters.append(seq[-1])
    assert len(set(letters)) == 5
    questions = [arc_input(tok, q) for q in questions]
    logits = [np.empty((len(q), len(q))) for q in questions]
    work = sorted(
        [(len(x), i, j, x) for i, q in enumerate(questions) for j, x in enumerate(q)]
    )
    positions = 0
    with torch.inference_mode():
        head = net.lm_head.weight[letters]
        assert net.lm_head.bias is None
        for startidx in range(0, len(work), 32):
            group = work[startidx : startidx + 32]
            width = group[-1][0]
            inputs = torch.tensor(
                [x + [0] * (width - n) for n, _, _, x in group], device=device
            )
            positions += inputs.numel()
            last = torch.tensor([n - 1 for n, *_ in group], device=device)
            h = net.model(input_ids=inputs, use_cache=False).last_hidden_state[
                torch.arange(len(group), device=device), last
            ]
            for (_, i, j, x), z in zip(group, (h @ head.T).cpu().numpy(), strict=True):
                logits[i][j] = np.roll(z[: len(logits[i])], j)
    assert all(np.isfinite(z).all() for z in logits)
    return dict(
        seconds=time.perf_counter() - start,
        positions=positions,
        first=[int(z[0].argmax()) for z in logits],
        mean=[int(z.mean(0).argmax()) for z in logits],
    )


def evaluate(root, folder, base, plain, device):
    prepare_science(root)
    qs = [q for name in SCIENCE_PINS for q in science_rows(root, name)]
    votes = {}
    for key, path in [
        ("base", base),
        ("plain", plain),
        ("predictive", folder / "standalone"),
    ]:
        votes[key] = infer(path, qs, device)
        with (folder / f"arc-{key}.json").open("x") as f:
            json.dump(votes[key], f)
        print(key, votes[key]["seconds"], flush=True)
    scores = {}
    offset = 0
    for name in SCIENCE_PINS:
        data = science_rows(root, name, blind=False)
        truth = np.array([q["choices"]["label"].index(q["answerKey"]) for q in data])
        scores[name] = {}
        for method in ("first", "mean"):
            s = {
                k: np.asarray(d[method][offset : offset + len(data)]) == truth
                for k, d in votes.items()
            }
            base_ok = s["base"]
            scores[name][method] = {
                k: dict(
                    n=len(data),
                    initial=int(base_ok.sum()),
                    correct=int(ok.sum()),
                    lost=int((base_ok & ~ok).sum()),
                    gained=int((~base_ok & ok).sum()),
                )
                for k, ok in s.items()
            }
            scores[name][method]["rescued"] = int(
                (base_ok & ~s["plain"] & s["predictive"]).sum()
            )
            scores[name][method]["additional_losses"] = int(
                (base_ok & s["plain"] & ~s["predictive"]).sum()
            )
        offset += len(data)
    with (folder / "arc.json").open("x") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ["root", "folder", "base", "plain"]:
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    evaluate(**vars(args))
