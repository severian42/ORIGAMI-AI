"""Positive control. A simulated instrument exposes the same fact in two conventions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from origami.api import Nexus


def check(p, answer):
    mode, x, y = p.split()
    return (int(x) > int(y)) == (answer == "yes")


def read(p):
    # A controlled sign feature, NOT a measured LLM or evidence of transfer on one.
    mode, x, y = p.split()
    s = 1 if int(x) > int(y) else -1
    if mode == "legacy":
        return [-0.8 * s, 0.6, 0, 0], [0, 0.3 * s], 0
    if mode.startswith("direct"):
        return [-0.8 * s, 0, 0.6, 0], [0, 0.3 * s], 0
    if mode.startswith("reverse"):
        return [0.8 * s, 0, 0, 0.6], [0, -0.3 * s], 0
    return [s, 0, 0, 0], [0, -1], 0


def pair(i, role, mode, skill):
    return dict(
        group=f"{mode}-{i}",
        role=role,
        skill=skill,
        cases=[
            dict(prompt=f"{mode} {x} {y}", answer=a)
            for x, y, a in ((i + 1, i, "yes"), (i, i + 1, "no"))
        ],
    )


def create():
    return Nexus(read, identity="instrument", verify=check, version="greater-than")


def prepared():
    m = create()
    m.learn([pair(1, "protect", "raw", "guard")])
    m.learn(
        [
            pair(i, r, "raw", "compare")
            for i, r in enumerate(("teach", "dev", "check"), 2)
        ]
    )
    m.isolate([pair(9, "repair", "legacy", "guard")])
    return m


def fresh():
    test = []
    for i in range(60, 64):
        for mode, skill in (
            ("raw", "compare"),
            ("legacy", "guard"),
            ("direct-new", "new"),
        ):
            g = pair(i, "test", mode, skill)
            for c in g["cases"]:
                p = c.pop("prompt")
                c["views"] = (
                    [p, p.replace("direct", "reverse")] if skill == "new" else [p]
                )
            test.append(g)
    return test


def run():
    m = prepared()
    probe = "direct-new 95 94"
    before = m.decide(probe)
    result = m.discover_views(
        [("direct 15 14", "reverse 15 14"), ("direct 22 23", "reverse 22 23")],
        review=lambda row: "yes" if check(row[0], "yes") else "no",
        limit=2,
    )
    print("Simulated instrument", result["decision"], result["trace"])
    print("Fresh input", before.answer, "to", m.decide(probe).answer)
    if result["decision"] != "discover_views":
        raise RuntimeError("Positive control failed")
    audit = m.qualify(fresh())
    print("Both conventions", audit["across_views"], "approved", audit["passed"])
    if not audit["passed"]:
        raise RuntimeError(audit["reasons"])
    with TemporaryDirectory() as d:
        path = Path(d) / "approved.json"
        pin = m.save(path, serving=True)
        print("Reopened", create().restore(path, sha256=pin).decide(probe))
    m.undo()
    print("Rolled back", m.decide(probe).answer)


if __name__ == "__main__":
    run()
