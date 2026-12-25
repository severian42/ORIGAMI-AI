"""Known-answer controller check with invented scores. No model or download."""

import numpy as np
from origami.evolve import DiscoveryFrame, StrategyDiscovery


def observe(name, i, correct):
    y = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
    score = (2 * (y[:, :, None] == np.arange(2)) - 1) * np.where(
        np.array(correct)[:, None, None], 2.0, -1.0
    )
    return DiscoveryFrame(
        checkpoint=f"{name}-{i}",
        keys=["north", "east", "south", "west"],
        targets=y,
        scores=score,
        protected={"original": True},
        parent=None if i == 0 else "base-0" if i == 1 else f"{name}-{i-1}",
        block=i,
        work=4 if i else 0,
    )


def branches():
    def late():
        for i in range(1, 9):
            yield observe("late", i, [0, 0, 0, 0] if i == 1 else [1, 1, 1, 1])

    def steady():
        for i in range(1, 9):
            yield observe("steady", i, [1, 1, 1, i >= 4])

    return dict(late=late(), steady=steady())


if __name__ == "__main__":
    base = observe("base", 0, [0, 0, 0, 0])
    for rule in ("accuracy", "persistent"):
        controller = StrategyDiscovery(blocks=8, rule=rule)
        receipt = controller.run(base, branches())
        controller.verify(base, branches(), receipt)
        print(
            rule,
            receipt["winner"],
            receipt["checkpoint"],
            receipt["charged"],
            "updates",
        )
