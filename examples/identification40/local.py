"""Learn a wildcard matcher by querying it. The predictor needs no copy of the pattern."""

from fnmatch import fnmatchcase
from origami.evolve import identify_system


def matches(steps):
    return int(fnmatchcase("".join(steps), "*u?v"))


def price(steps):
    return 1 + len(steps) // 5 + int("v" in steps)


if __name__ == "__main__":
    receiver = identify_system(
        ["u", "v", "w"], matches, cost=price, budget=2400, seed=421
    )
    print(receiver.explain())
    if not receiver.accepted:
        raise SystemExit("Keep using the original matcher.")
    for name, op in receiver.operations().items():
        print(name, op["kind"], op.get("targets"))
    for word in ("uwv", "uvw", "w" * 46 + "uwv"):
        result = receiver.predict(list(word), trace=True)
        print(word, result["answer"], result["states"][-4:])
        # External check after fitting, outside the experiment budget.
        if result["answer"] != matches(word):
            raise SystemExit("Independent check failed.")
