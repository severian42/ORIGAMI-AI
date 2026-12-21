"""Reconstruct an API migration. Never execute model output or edit source files."""

import argparse
import ast
import difflib

import origami


def valid(source, candidate):
    # An independent syntactic policy for this one named API migration.
    before = ast.parse(source, mode="eval")
    after = ast.parse(candidate, mode="eval")
    if not isinstance(before.body, ast.Call) or not isinstance(
        before.body.func, ast.Attribute
    ):
        return False
    if before.body.func.attr != "fetch":
        return False
    before.body.func.attr = "retrieve"
    return ast.dump(before) == ast.dump(after)


def run(m):
    def call(name, method):
        return f'client.{method}("{name}", timeout=10)'

    pairs = [
        (call(s, "fetch"), call(s, "retrieve")) for s in ("orders", "posts", "files")
    ]
    move = m.learn(pairs)
    source = call("invoices", "fetch")
    try:
        endpoint = m.reconstruct(source, move)
    except ValueError as exc:
        print("No supported endpoint", exc)
        return None
    # The target has already been constructed when candidate patches arrive.
    choices = [
        call("orders", "retrieve"),
        call("invoices", "retrieve").replace("10", "30"),
        call("invoices", "retrieve"),
        call("invoices", "delete"),
    ]
    match = m.match(endpoint, choices, min_gap=0.00001)
    print("Layer support", endpoint.support, "ranking", match.order)
    if not match.answer or not valid(source, match.answer):
        print("Review required. No patch proposed.")
        return None
    print(
        "\n".join(
            difflib.unified_diff(
                [source], [match.answer], "before", "proposal", lineterm=""
            )
        )
    )
    return match.answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    args = p.parse_args()
    with origami.from_pretrained(args.checkpoint, backend=args.backend) as model:
        run(model)
        print("Work", model.work)
