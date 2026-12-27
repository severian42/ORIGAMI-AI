"""Two independently checked ticket rules with a private replay and rollback."""

import argparse
from origami import AdaptiveConsolidation


def ticket(team, a, b):
    return [
        (f"{team} {i}. {a} this ticket.", f"{team} {i}. {b} this ticket.")
        for i in range(40, 66)
    ]


def run(path, backend, out, steps, strategy):
    data = [ticket("Dispatch", "Open", "Close"), ticket("Returns", "Resolve", "Reopen")]
    key = {text: y for pairs in data for pair in pairs for text, y in zip(pair, "AB")}

    def verify(p, y):
        return key.get(p) == y

    prompts = [
        "Dispatch 95. Open this ticket.",
        "Returns 77. Resolve this ticket.",
        "Dispatch 85. Close this ticket.",
        "Returns 90. Reopen this ticket.",
    ]

    def session():
        return AdaptiveConsolidation(
            path, backend=backend, steps=steps, strategy=strategy
        )

    with session() as s:
        for lesson in data:
            r = s.teach(
                lesson[:12], calibrate=lesson[12:18], checks=lesson[18:], verify=verify
            )
            print(r["action"], round(r["seconds"], 3), s.predict(prompts, trace=True))
            if s.version == 1:
                first = s.predict(prompts)
        final = s.predict(prompts)
        assert s.predict(prompts, version=1) == first
        s.save(out)
    with session() as s:
        s.restore(out, verify=verify)
        assert s.predict(prompts) == final
        s.rollback(verify=verify)
        assert s.predict(prompts) == first
        print("Verified replay and rollback")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--backend", default="auto")
    p.add_argument("--steps", default=24, type=int)
    p.add_argument(
        "--strategy",
        default="adaptive",
        choices=("adaptive", "memory", "lora", "average", "global", "local"),
    )
    a = p.parse_args()
    run(a.model, a.backend, a.out, a.steps, a.strategy)
