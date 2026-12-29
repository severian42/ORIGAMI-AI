"""Positive control with three sensor calibrations and a numeric verifier."""

from pathlib import Path
from tempfile import TemporaryDirectory
from origami.api import Nexus


def check(prompt, answer):
    _, a, b = prompt.split()
    return (int(a) > int(b)) == (answer == "yes")


def read(prompt):
    # Original training can overpower an otherwise reliable reversed sensor.
    mode, _, _ = prompt.split()
    sign = 1 if check(prompt, "yes") else -1
    if mode == "left":
        return [-0.8 * sign, 0.6, 0], [0, 0.3 * sign], 0
    if mode == "right":
        return [-0.8 * sign, 0, 0.6], [0, 0.3 * sign], 0
    return [sign, 0, 0], [0, -1], 0


def pair(i, role, mode):
    return dict(
        role=role,
        skill=dict(main="compare", left="guard", right="new")[mode],
        group=f"{mode}-{i}",
        cases=[
            dict(prompt=f"{mode} {i+2} {i}", answer="yes"),
            dict(prompt=f"{mode} {i} {i+2}", answer="no"),
        ],
    )


def build():
    return Nexus(read, identity="instrument", verify=check, version="integer-1")


def run():
    model = build()
    model.learn([pair(0, "protect", "main") | {"skill": "guard"}])
    model.learn(
        [pair(i, r, "main") for i, r in enumerate(("teach", "dev", "check"), 1)]
    )
    model.isolate([pair(10, "repair", "left")])
    hidden = "right 102 100"
    before = model.decide(hidden)
    # No answers or pair membership in the discovery pool.
    log = model.discover(
        ["main 21 23", "right 40 42", "right 48 46"],
        limit=1,
        review=lambda p: "yes" if check(p, "yes") else "no",
    )
    print("Verified", log["trace"])
    after = model.decide(hidden)
    print("Different input", before.answer, "to", after.answer)
    test = [
        pair(i, "test", k) for i in range(60, 64) for k in ("main", "left", "right")
    ]
    result = model.qualify(test)
    print("Independent qualification", result["passed"], result["reasons"])
    with TemporaryDirectory() as folder:
        if result["passed"]:
            out = Path(folder) / "receiver.json"
            pin = model.save(out, serving=True)
            print("Reloaded", build().restore(out, sha256=pin).decide(hidden))
        model.undo()
        print("Restored", model.decide(hidden).answer)


if __name__ == "__main__":
    run()
