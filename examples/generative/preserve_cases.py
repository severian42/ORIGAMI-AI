"""Probes whose failures were already known in the previous release."""

from cases import probes
from transfer import probes as stress


def protection():
    data = probes(2)
    code, math = [], []
    for i in [4, 41, 56, 57]:
        kind, q, ref, x = stress()[i]
        if kind == "coding":
            code.append(dict(prompt=q, answer=" " + f"{x} * {x} * {x}"))
        else:
            math.append(dict(prompt=q, answer=" " + ref))
    data["coding"] += code
    data["reasoning"] += math
    return data


def independent():
    """New prompts and new variable names. Deliberately no shared fitted items."""
    import random

    rng = random.Random(4937)
    reasoning = []
    for i in range(24):
        a, b = divmod(i, 6)
        x, y = a + 2, b + 2
        reasoning.append(
            dict(
                prompt=f"Sum the numbers.\n2 + 8 = 10\n{x} + {y} =",
                answer=" " + str(x + y),
            )
        )
    equations = set()
    while len(equations) < 32:
        a, b, c = (rng.randint(1, 9) for _ in range(3))
        if a + b < c or (a, b, c) in equations:
            continue
        equations.add((a, b, c))
        reasoning.append(
            dict(
                prompt=f"Work it out.\n8 + 6 - 2 = 12\n{a} + {b} - {c} =",
                answer=" " + str(a + b - c),
            )
        )
    coding = []
    for name, doc, expr in [
        ("cube", "its cube", "x * x * x"),
        ("square", "its square", "x * x"),
        ("increment", "one more than the input", "x + 1"),
        ("decrement", "one less than the input", "x - 1"),
    ]:
        for v in ("digit", "num", "operand", "amount", "size", "val", "arg", "data"):
            coding.append(
                dict(
                    prompt=f'def {name}({v}):\n    """Return {doc}."""\n    return',
                    answer=" " + expr.replace("x", v),
                )
            )
    facts = [
        ("Switzerland", "Bern"),
        ("Latvia", "Riga"),
        ("Slovenia", "Ljubljana"),
        ("Uganda", "Kampala"),
        ("Tunisia", "Tunis"),
        ("Congo-Brazzaville", "Brazzaville"),
        ("Belarus", "Minsk"),
        ("Estonia", "Tallinn"),
        ("Slovakia", "Bratislava"),
        ("Lithuania", "Vilnius"),
        ("Jamaica", "Kingston"),
        ("Albania", "Tirana"),
        ("Mongolia", "Ulaanbaatar"),
        ("Armenia", "Yerevan"),
        ("Bahrain", "Manama"),
        ("Ghana", "Accra"),
    ]
    knowledge = [
        dict(prompt=f"France -> Paris\nGermany -> Berlin\n{k} ->", answer=" " + city)
        for k, city in facts
    ]
    return dict(reasoning=reasoning, coding=coding, knowledge=knowledge)
