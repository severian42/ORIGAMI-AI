"""Three trusted measurements, one unseen composition. Run locally without a model."""

from origami.evolve import RelationSpace


# Simulated checker for a device which exposes relation codes with unknown axes.
# Only this function can read the synthetic calibration map.
def check(path):
    names = "keicwgatn"
    east = sum(names.index(k) % 3 - 1 for k in path)
    north = sum(names.index(k) // 3 - 1 for k in path)
    return names[4 + (east > 0) - (east < 0) + 3 * ((north > 0) - (north < 0))]


if __name__ == "__main__":
    inverse = dict(a="i", i="a", k="n", n="k", c="g", g="c", t="e", e="t", w="w")
    learner = RelationSpace.compass(inverse).session()
    target = ["g", "g", "c", "t"]
    print("Before review", learner.compose(target), learner.remaining, "possible maps")
    learner.teach(check, budget=3, policy="greedy")
    for r in learner.trace:
        print(*r["path"], "->", r["answer"], "  maps left", r["after"])
    result = learner.compile().compose(target)
    if result != check(target):
        raise ValueError("Independent check failed")
    print("New path", target, "->", result)
