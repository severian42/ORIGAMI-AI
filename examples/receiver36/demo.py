"""Exercise the receiver policy on known-answer controls without model weights."""

import numpy as np
from origami.evolve import ReceiverFrame, ReceiverPolicy


def demo():
    y = np.arange(16) % 2
    gold = np.stack([y, 1 - y], 1)
    correct = np.eye(2)[gold] * 3.0

    def snapshot(z, step=0, protect=True):
        return ReceiverFrame(
            f"state-{step}",
            [f"source-{i}" for i in range(len(y))],
            y,
            z[:, None],
            {"prior": protect},
            step,
            "state-0" if step else None,
        )

    blocked = snapshot(correct, 4, False)
    learned = snapshot(correct, 4)
    for name, start, training in [
        ("healthy", correct, [learned]),
        ("slot bias", correct + [10.0, 0.0], [learned]),
        ("no distinction", np.zeros_like(correct), [learned]),
        ("lost skill", np.zeros_like(correct), [blocked]),
    ]:
        p = ReceiverPolicy(max_updates=4)
        base = snapshot(start)
        d = p.run(base, calibration_size=8, inverse=[1, 0], trials=training)
        p.verify(d, base, trials=training)
        print(
            name,
            d["choice"]["action"],
            d["choice"]["method"],
            d["updates_spent"],
            "updates",
        )


if __name__ == "__main__":
    demo()
