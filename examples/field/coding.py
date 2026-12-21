"""Reconstruct an API migration. Never execute model output or edit source files."""

import argparse
import ast
import difflib

import origami


def valid(source, candidate):
    # An independent syntactic policy for this one named API migration.
    try:
        before = ast.parse(source, mode="eval")
        after = ast.parse(candidate, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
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

    # A smaller gap increases coverage. Only the independent AST guard can
    # approve the endpoint and timeout. Exercise both outcomes on every run.
    def check(pool):
        proposal = m.match(endpoint, pool, min_gap=0.00001)
        return proposal, proposal.checked(lambda text: valid(source, text))

    _, negative = check([c for c in choices if not valid(source, c)])
    if negative.answer is not None:
        raise RuntimeError("Invalid patch accepted")
    print(
        "Valid patch removed. Review required.", negative.disposition, negative.reason
    )
    match, decision = check(choices)
    print("Layer support", endpoint.support, "ranking", match.order)
    if decision.answer is None:
        print("Review required. No patch proposed.")
        return None
    print(
        "\n".join(
            difflib.unified_diff(
                [source], [decision.answer], "before", "proposal", lineterm=""
            )
        )
    )
    return decision.answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    p.add_argument(
        "--device",
        default="auto",
        help="Use cpu for HF on CPU, or auto for the backend default",
    )
    args = p.parse_args()
    with origami.from_pretrained(
        args.checkpoint, backend=args.backend, device=args.device
    ) as model:
        run(model)
        print("Work", model.work)
