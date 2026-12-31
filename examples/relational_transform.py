"""Teach a tiny receiver to follow whichever field a demonstration preserved.

The values, states and receiver in this offline example are artificial.
"""

import numpy as np

from origami.evolve import RelationalTransform


def family(start):
    u, v, a, b, c, d, e, f = range(start, start + 8)
    updates = [(c, e), (f, d)]
    for rule, demo in enumerate([(u, a), (b, v)]):
        for reverse in range(2):
            candidates = updates[::-1] if reverse else updates
            fields = [(u, v), demo, (c, d), *candidates]
            yield np.eye(32)[np.ravel(fields)], rule ^ reverse


def logits(h):
    return np.column_stack((h[:, 0], -h[:, 0]))


def main():
    rows = list(family(0)) + list(family(8))
    fields, labels = map(np.array, zip(*rows))
    states = np.tile([0.01, 1.0], (len(rows), 1))
    other_task = states * [1, -1]
    # Exact gradient of logit A minus logit B through this receiver.
    gradients = np.tile([2.0, 0.0], (len(rows), 1))
    adapter = RelationalTransform.fit(
        fields, states, labels, gradients, protected=other_task
    )

    novel, expected = map(np.array, zip(*family(16)))
    before = states[:4]
    after = adapter.apply(novel, before, dose=0.1)
    preserved = adapter.apply(novel, other_task[:4], dose=0.1)
    for name, h in [("Before", before), ("After", after)]:
        print(name, logits(h).argmax(1).tolist())
    print("Expected", expected.tolist())
    assert np.array_equal(logits(after).argmax(1), expected)
    assert np.array_equal(preserved, other_task[:4])
    assert np.array_equal(adapter.apply(novel, before, dose=0), before)


if __name__ == "__main__":
    main()
