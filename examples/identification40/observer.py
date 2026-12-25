"""Learner side of the line protocol. The only simulator response is a scalar."""

import json, sys
from origami.evolve.identification import _identify, identify_system

SYMBOLS = ("u", "v", "w")


def price(w):
    return 1 + len(w) // 5 + int("v" in w)


def write(v):
    print(json.dumps(v, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    for line in sys.stdin:
        cfg = json.loads(line)

        def ask(w):
            write(list(w))
            return json.loads(input())

        if cfg["policy"] == "auto":
            r = identify_system(
                SYMBOLS, ask, cost=price, budget=cfg["budget"], seed=cfg["seed"]
            )
        else:
            r = _identify(
                SYMBOLS,
                ask,
                cfg["budget"],
                price,
                "auto",
                cfg["seed"],
                20,
                cfg["policy"],
            )
        r.verify()
        write(dict(report=r.report, operations=r.operations()))


if __name__ == "__main__":
    main()
