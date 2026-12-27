"""Local example. In an application, replace the checker with the ticketing system."""

import argparse
from pathlib import Path
from origami import DynamicEngram


def lesson(label, a, b, lo, n):
    return [
        (f"{label} {i}. {a} the ticket.", f"{label} {i}. {b} the ticket.")
        for i in range(lo, lo + n)
    ]


def run(path, backend, out):
    sessions = [("Dispatch", "Open", "Close"), ("Returns", "Resolve", "Reopen")]
    key = {
        p: y
        for label, a, b in sessions
        for pair in lesson(label, a, b, 10, 30)
        for p, y in zip(pair, "AB")
    }

    def verify(text, code):
        return key.get(text) == code

    with DynamicEngram(path, backend=backend) as engine:
        for data in sessions:
            pairs = lesson(*data, 10, 12)
            print(
                engine.correct(
                    [p[::-1] for p in pairs], checks=lesson(*data, 30, 6), verify=verify
                )
            )
        new = [p for spec in sessions for p in lesson(*spec, 51, 1)[0]]
        decision = engine.predict(new, trace=True)
        print(decision)
        engine.save(out)
    with DynamicEngram(path, backend=backend) as another:
        version = another.restore(out, verify=verify)
        assert another.predict(new) == decision["answers"]
        if version:
            print("Restored previous version", another.rollback(verify=verify))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    run(a.model, a.backend, a.out)
