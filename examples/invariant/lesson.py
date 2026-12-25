"""Run a small, export-gated sentiment lesson on a local Qwen3 checkpoint."""

import argparse
from pathlib import Path
from origami import RSI
from origami.evolve import starter
from study import load


def chat(text):
    if "<|" in text:
        raise ValueError("Unexpected chat delimiter")
    return (
        "<|im_start|>system\nPick the correct option. Give only A or B.<|im_end|>\n"
        "<|im_start|>user\n" + text.strip() + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def sentiment(data):
    def reviews(part):
        return [x for x in load(data, part) if x.key.startswith("sst2-")]

    train = reviews("train")
    splits = {
        "teach": train[:32],
        "practice": train[32:48],
        "calibration": train[48:64],
        "reference": train[64:],
        "validation": reviews("dev"),
        "test": reviews("eval")[:32],
    }
    rows = [
        dict(
            id=name + "-" + x.key, split=name, text=x.text, answer=x.choices[x.correct]
        )
        for name, group in splits.items()
        for x in group
    ]
    old = starter()

    def completion(row):
        system = "Complete the final line. Output only the missing number, expression or name."
        if row["prompt"].startswith("def "):
            system = "Fill in the Python expression after return. Output only the expression. Omit the return keyword, backticks and comments."
        prompt = chat(row["prompt"]).replace(
            "Pick the correct option. Give only A or B.", system, 1
        )
        return dict(row, prompt=prompt, answer=row["answer"].strip())

    protection = dict(anchors=[completion(x) for x in old["anchors"]])
    for part in ("validation", "test"):
        protection[part] = {
            k: [completion(x) for x in old[part][k]]
            for k in ("coding", "reasoning", "knowledge")
        }
    return RSI.invariant(
        rows,
        instruction="What is the sentiment?",
        labels=("negative", "positive"),
        wrap=chat,
        protection=protection,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=["hf", "mlx"], default="mlx")
    p.add_argument(
        "--objective",
        choices=["random", "augment", "relational", "worst", "consistency"],
        default="relational",
    )
    args = p.parse_args()
    decision = sentiment(args.data).run(
        args.model,
        out=args.out,
        records=True,
        backend=args.backend,
        settings=dict(
            batch=16,
            steps=16,
            rounds=1,
            depth=2,
            lr=0.00012,
            format_objective=args.objective,
        ),
    )
    print("Accepted", decision["accepted"])
    print("Every layout and both orders", decision["report"]["format_audit"])
