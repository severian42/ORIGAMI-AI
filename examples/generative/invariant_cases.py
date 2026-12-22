"""Independent operand triples and fresh variable names across controlled edits."""

from random import Random
from itertools import product
from preserve_cases import protection, independent
from cases import tests


def row(q, a, p=None):
    return dict(prompt=q, answer=" " + str(a), **({} if p is None else dict(pair=p)))


def code(x, cube, style):
    name = "cube" if cube else "square"
    doc = ("its " + name) if not style else ("the " + name + " of the argument")
    return row(
        f'def {name}({x}):\n    """Return {doc}."""\n    return',
        " * ".join([x] * (2 + cube)),
    )


def watched():
    d = protection()
    for x in ["value", "number", "n", "key", "count", "item", "base", "length"]:
        for cube in [False] if x in ("value", "number") else [False, True]:
            d["coding"].append(code(x, cube, False))
    for i in range(5, 10):
        for k in (9, 10, 11, 12):
            j = k + 2 - i
            d["reasoning"].append(row(f"Calculate.\n5 + 4 - 1 = 8\n{i} + {j} - 2 =", k))
    return d


def challenge():
    # Change one operand or one operation within each pair. Balance answers by design.
    out = dict(reasoning=[], coding=[])
    rng = Random(1718)
    excluded = {
        r["prompt"].splitlines()[-1]
        for r in independent()["reasoning"] + watched()["reasoning"]
    }
    fmt = ["Solve this sum.\n7 + 6 - 1 = 12\n", "Arithmetic practice\n4 + 9 - 2 = 11\n"]
    for k in (8, 10, 12, 14):
        choices = [
            (a, b, c)
            for a, b, c in product(range(2, 12), range(1, 9), range(1, 9))
            if a + b - c == k
            and all(f"{a} + {b+j} - {c} =" not in excluded for j in [0, 1])
        ]
        rng.shuffle(choices)
        for t, (a, b, c) in enumerate(choices[:12]):
            for j in (0, 1):
                out["reasoning"].append(
                    row(fmt[t % 2] + f"{a} + {b+j} - {c} =", k + j, f"r{k}.{t}")
                )
    for i, x in enumerate(
        "distance cost width height area radius code score rate total offset price quantity index power limit age size2 speed start level output delta factor".split()
    ):
        for cube in (False, True):
            out["coding"].append(dict(code(x, cube, True), pair=f"c{i}"))
    return out


def audit():
    result = tests()
    for panel in (independent(), challenge()):
        for k, v in panel.items():
            result[k] += v
    return result
