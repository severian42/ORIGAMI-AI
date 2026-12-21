"""Negative control for a candidate-ranking workflow. No orders are actually changed."""

import argparse
import json

import origami


def record(item, qty=2, *, state="pending", reverse=False):
    data = dict(item=item, state=state, qty=qty)
    return json.dumps(dict(reversed(data.items())) if reverse else data)


def permitted(source, proposal):
    # Canonical equality is deliberately strict for this fixed serializer.
    old = json.loads(source)
    if old["state"] != "pending":
        return False
    old["state"] = "sent"
    return proposal == json.dumps(old)


def run(m):
    change = m.learn([(record(item), record(item, state="sent")) for item in "ABC"])
    for item, n, reverse in [
        ("D", 2, False),
        ("E", 4, False),
        ("box21", 2, False),
        ("F", 2, True),
    ]:
        source = record(item, n, reverse=reverse)

        def sent(name, qty):
            return record(name, qty, state="sent", reverse=reverse)

        correct = sent(item, n)
        pool = [
            sent(item, n + 1),
            record(item, n, state="held", reverse=reverse),
            correct,
            sent("A", n),
            source,
        ]
        for present in (True, False):
            options = [x for x in pool if present or x != correct]
            rank = m.rank(source, options, relation=change)
            decision = rank.checked(lambda candidate: permitted(source, candidate))
            if decision.answer is not None and (
                not present or decision.answer != correct
            ):
                raise AssertionError("Unsafe change passed validation")
            print(
                json.dumps(
                    dict(
                        item=item,
                        available=present,
                        proposal=decision.proposal,
                        decision=decision.disposition,
                        answer=decision.answer,
                    )
                )
            )
    print(json.dumps(m.work))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--backend", choices=["auto", "hf", "mlx"], default="auto")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    with origami.from_pretrained(
        args.checkpoint, backend=args.backend, device=args.device
    ) as model:
        run(model)
