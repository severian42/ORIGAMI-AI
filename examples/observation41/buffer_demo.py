"""Learn what a three-slot buffer will do from a pair of noisy-looking indicators."""

from collections import deque
from itertools import product
from random import Random

from origami.evolve import discover_observations

BUTTONS = ["low", "high", "reverse"]
FEES = {"amber": 1, "blue": 1, "red": 1, "green": 1, "white": 2}


def apply(steps, start=(0, 0, 0)):
    x = deque(start, maxlen=3)
    for name in steps:
        if name == "reverse":
            x.reverse()
        elif name in ("low", "high"):
            x.append(int(name == "high"))
        else:
            raise ValueError(name)
    return tuple(x)


def indicators(seed, start=(0, 0, 0)):
    rng = Random(seed)

    def observe(steps, requested):
        # One fresh offset per synchronized read. Neither light has a bias.
        offset = rng.randrange(2)
        row = {
            "amber": rng.randrange(2),
            "blue": offset,
            "red": rng.randrange(2),
            "green": offset ^ apply(steps, start)[0],
            "white": rng.randrange(2),
        }
        return {k: row[k] for k in requested}

    return observe


def run():
    prior = None
    for name, task in [
        ("oldest", lambda x: x[0]),
        ("majority", lambda x: int(sum(x) >= 2)),
    ]:
        model = discover_observations(
            BUTTONS,
            FEES,
            indicators(84),
            target=lambda steps: task(apply(steps)),
            budget=7200,
        )
        print(name, model.explain())
        if not model.accepted:
            raise RuntimeError(model.report["reasons"])
        r = model.report
        if prior is not None:
            if (
                prior["rules"] != r["rules"]
                or prior["model"]["next"] != r["model"]["next"]
            ):
                raise ValueError("Question changed the observation model")
        prior = r
        for rule in r["rules"]:
            print([r["sensors"][i] for i in rule["indices"]], rule["table"])
        print(
            "State-separating suffixes",
            [[BUTTONS[i] for i in t] for t in r["model"]["experiments"]],
        )
        long_words = [list(w) * 6 for w in product(BUTTONS, repeat=5)]
        correct = sum(
            y == task(apply(w))
            for w, y in zip(long_words, model.predict_many(long_words))
        )
        if correct != len(long_words):
            raise ValueError("Incorrect composition")
        total = 0
        for i, start in enumerate(product((0, 1), repeat=3)):
            # The model can experiment on fresh copies of this unknown buffer.
            row = model.diagnose(indicators(500 + i, start), budget=32)
            if row["answer"] != task(start):
                raise ValueError("Incorrect diagnosis")
            total += row["spent"]
        print(f"{correct} compositions, 8 unknown buffers, {total} units for diagnosis")
        print("Last diagnosis", row["trace"])


if __name__ == "__main__":
    run()
