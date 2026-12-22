"""Secondary cross-format probes on the already exported models. No generated code runs."""

import ast, operator, argparse, json, random, math
from pathlib import Path

FACTS = [
    ("The largest planet in our solar system is", "Jupiter"),
    ("The chemical symbol for gold is", "Au"),
    ("The chemical symbol for sodium is", "Na"),
    ("The chemical symbol for oxygen is", "O"),
    ("The chemical symbol for iron is", "Fe"),
    ("The chemical symbol for potassium is", "K"),
    ("The chemical formula for water is", "H2O"),
    ("The first month of the year is", "January"),
    ("The last month of the year is", "December"),
    ("The day after Tuesday is", "Wednesday"),
    ("The day before Friday is", "Thursday"),
    ("The opposite of hot is", "cold"),
    ("The opposite of up is", "down"),
    ("The opposite of east is", "west"),
    ("The opposite of north is", "south"),
    ("The color of a ripe banana is", "yellow"),
    ("The color of fresh grass is", "green"),
    ("The color of a clear daytime sky is", "blue"),
    ("The primary language spoken in Brazil is", "Portuguese"),
    ("The primary language spoken in Germany is", "German"),
    ("The primary language spoken in France is", "French"),
    ("The largest ocean on Earth is the", "Pacific Ocean"),
    ("The nearest star to Earth is the", "Sun"),
    ("The highest mountain above sea level is", "Mount Everest"),
]
EXPRS = [
    ("square", "its square", "x*x"),
    ("cube", "its cube", "x*x*x"),
    ("twice", "twice the input", "2*x"),
    ("triple", "three times the input", "3*x"),
    ("negate", "the negative of the input", "-x"),
    ("increment", "one more than the input", "x+1"),
    ("decrement", "one less than the input", "x-1"),
    ("half", "the input divided by two", "x/2"),
]


def probes():
    rng = random.Random(17)
    data = []
    equations = set()
    while len(equations) < 48:
        a, b, c = (rng.randrange(1, 10) for _ in range(3))
        if a + b < c or (a, b, c) in equations:
            continue
        equations.add((a, b, c))
        data.append(
            (
                "reasoning",
                f"Solve.\n10 + 4 - 3 = 11\n{a} + {b} - {c} =",
                str(a + b - c),
                None,
            )
        )
    for name, doc, expr in EXPRS:
        for x in ("x", "n", "value", "number", "v", "a"):
            data.append(
                (
                    "coding",
                    f'def {name}({x}):\n    """Return {doc}."""\n    return',
                    expr.replace("x", x),
                    x,
                )
            )
    for q, a in FACTS:
        data.append(
            (
                "knowledge",
                "Complete the facts.\nThe largest continent is Asia.\n" + q,
                a,
                None,
            )
        )
    return data


def signature(text, name):
    """Parse a tiny arithmetic grammar, never evaluate source or call generated functions."""
    if not text or len(text) > 120:
        return None
    try:
        tree = ast.parse(text, mode="eval")
        if len(list(ast.walk(tree))) > 28:
            return None

        def f(node, x):
            if isinstance(node, ast.Name) and node.id == name:
                return x
            if (
                isinstance(node, ast.Constant)
                and type(node.value) in (int, float)
                and abs(node.value) <= 100
            ):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -f(node.operand, x)
            if isinstance(node, ast.BinOp):
                left, right = f(node.left, x), f(node.right, x)
                if isinstance(node.op, ast.Pow) and right in (2, 3):
                    return left**right
                op = {
                    ast.Add: operator.add,
                    ast.Sub: operator.sub,
                    ast.Mult: operator.mul,
                    ast.Div: operator.truediv,
                }[type(node.op)]
                return op(left, right)
            raise ValueError

        values = [f(tree.body, x) for x in (-7.0, -1.0, 0.0, 0.25, 1.0, 2.0, 5.0, 11.0)]
        if all(map(math.isfinite, values)):
            return values
    except (ValueError, KeyError, SyntaxError, ArithmeticError, RecursionError):
        return None


def correct(item, answer):
    kind, _, ref, x = item
    if not answer:
        return False
    if kind == "coding":
        expected = signature(ref, x)
        if expected is None:
            raise ValueError("Invalid reference expression")
        return expected == signature(answer, x)
    return answer.rstrip(".").casefold() == ref.casefold()


def assess(model, data, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    net = (
        AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.float32, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    groups = {}
    for i, (_, prompt, _, _) in enumerate(data):
        ids = tok.encode(prompt, add_special_tokens=False)
        groups.setdefault(len(ids), []).append((i, ids))
    outputs = [None] * len(data)
    with torch.inference_mode():
        for length, rows in groups.items():
            ids = torch.tensor([r[1] for r in rows], device=device)
            out = net.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                num_beams=1,
                max_new_tokens=14,
                pad_token_id=tok.eos_token_id,
            )
            for (i, _), tokens in zip(rows, out[:, length:].tolist()):
                stop = tok.eos_token_id in tokens
                if stop:
                    tokens = tokens[: tokens.index(tok.eos_token_id)]
                text = tok.decode(tokens, clean_up_tokenization_spaces=False)
                if stop or "\n" in text:
                    outputs[i] = text.split("\n", 1)[0].strip()
    return outputs


def run(base, folder, device):
    data = probes()
    score = {}
    for arm in ["base", "distill", "relational"]:
        pred = assess(base if arm == "base" else folder / arm, data, device)
        with (folder / f"transfer-{arm}.json").open("x") as f:
            json.dump(pred, f)
        ok = [correct(item, value) for item, value in zip(data, pred, strict=True)]
        if arm == "base":
            initial = ok
        stats = {}
        for k in ("reasoning", "coding", "knowledge"):
            indices = [i for i, item in enumerate(data) if item[0] == k]
            stats[k] = dict(
                n=len(indices),
                correct=sum(ok[i] for i in indices),
                lost=sum(initial[i] and not ok[i] for i in indices),
                gained=sum(not initial[i] and ok[i] for i in indices),
            )
        score[arm] = stats
        print(arm, stats, flush=True)
    with (folder / "transfer.json").open("x") as f:
        json.dump(score, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    run(a.model, a.folder, a.device)
