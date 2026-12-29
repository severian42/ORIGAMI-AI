"""A no-download positive control for verified learning with a known representation."""

import tempfile
from pathlib import Path
import numpy as np
from origami.api import Nexus


def sensor(p):
    # Transparent toy receiver. One latent axis encodes the difference.
    _, left, right = p.split()
    return np.array([int(left) - int(right), 1]), np.array([1, 0]), 0


def check(p, a):
    _, left, right = p.split()
    return (float(left) > float(right)) == (a == "yes")


def tickets():
    for i in range(1, 13):
        for x, y in ((i + 2, i), (i, i + 2)):
            yield dict(
                skill="greater",
                group=f"pair-{i}",
                request=f"greater {x} {y}",
                outcome=x > y,
            )


def run():
    with tempfile.TemporaryDirectory() as folder:

        def build():
            return Nexus(
                sensor, identity="two-axis-demo", verify=check, version="numeric-1"
            )

        def pair(i, role, skill):
            return dict(
                skill=skill,
                role=role,
                group=f"{skill}-{i}",
                cases=[
                    dict(prompt=f"greater {i+3} {i}", answer="yes"),
                    dict(prompt=f"greater {i} {i+3}", answer="no"),
                ],
            )

        learner = build()
        learner.learn([pair(100, "protect", "guard")])
        p = "greater 80 60"
        print("Before", learner.decide(p))
        receipt = learner.learn(tickets())
        print(receipt["decision"], receipt["gate"])
        path = Path(folder) / "receiver.json"
        print(
            "Export check",
            learner.qualify(
                [
                    pair(i, "test", k)
                    for k, start in [("guard", 120), ("greater", 140)]
                    for i in range(start, start + 4)
                ]
            )["passed"],
        )
        pin = learner.save(path, serving=True)
        serving = build().restore(path, sha256=pin)
        print("After reload", serving.decide(p))
        learner.undo()
        print("After rollback", learner.decide(p))


if __name__ == "__main__":
    run()
