"""A controlled sensor reversal. All labels come from a numeric comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
from origami.api import Nexus


def verify(prompt, answer):
    _, left, right = prompt.split()
    return (int(left) > int(right)) == (answer == "yes")


def sensor(prompt):
    # A learned direction has the wrong sign under the second sensor.
    mode, left, right = prompt.split()
    sign = 1 if int(left) > int(right) else -1
    if mode == "reverse":
        return [-0.8 * sign, 0.6], [0, 0.3 * sign], 0
    return [sign, 0], [0, -1], 0


def pair(i, role, skill="order", mode="normal"):
    a, b = i, i + 2
    return dict(
        skill=skill,
        role=role,
        group=f"{mode}-{i}",
        cases=[
            dict(prompt=f"{mode} {b} {a}", answer="yes"),
            dict(prompt=f"{mode} {a} {b}", answer="no"),
        ],
    )


def run():
    def build():
        return Nexus(sensor, identity="sensor-v1", verify=verify, version="integer")

    model = build()
    model.learn([pair(0, "protect", "guard")])
    model.learn(
        [pair(i, r) for i, r in enumerate(("teach", "practice", "dev", "check"), 1)]
    )
    question = "reverse 82 80"
    print("Full correction", model.decide(question))
    receipt = model.isolate([pair(10, "repair", "guard", "reverse")])
    print("Calibration", receipt["evidence"])
    print("One unseen request", model.explain(question))
    test = [pair(j, "test") for j in range(20, 24)] + [
        pair(j, "test", "guard", "reverse") for j in range(24, 28)
    ]
    print("Passed", model.qualify(test)["passed"])
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "receiver.json"
        pin = model.save(path, serving=True)
        print("Pinned reload", build().restore(path, sha256=pin).decide(question))
    model.undo()
    print("After undo", model.decide(question))


if __name__ == "__main__":
    run()
