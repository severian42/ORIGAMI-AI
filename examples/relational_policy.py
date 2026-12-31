"""Teach when to follow, reverse, compose, or leave a receiver alone."""

from itertools import product

import numpy as np

from origami.evolve import RelationalPolicy, response_codes


def main():
    # In a real application these are measured signs of a historical
    # match and a column correspondence. A third factor is unrelated.
    history, layout, unrelated = np.array(list(product([1, -1], repeat=3))).T
    signals = np.column_stack([history, history * layout])
    # Binary answers verified by an independent source for four lessons.
    answers = (np.array([history, -history, unrelated, history * layout]) < 0).astype(
        int
    )
    # Toy vectors stand in for independently encoded language clauses.
    use, reverse, ignore = np.eye(3)
    printed, mapped = np.eye(2)
    policy = RelationalPolicy.fit(
        [use, reverse, ignore, use],
        [printed, printed, printed, mapped],
        signals,
        answers,
    )
    print("Measured lesson effects", response_codes(signals, answers).tolist())

    # No training row asked to invert after mapping.
    decisions = policy.decide(
        [use, reverse, use, reverse, ignore],
        [printed, printed, mapped, mapped, mapped],
        [[1, -1]] * 5,
        margin=0.05,
    )
    assert [d.effect for d in decisions] == [1, -1, 2, -2, 0]
    states = np.tile([0.0, 1.0], (len(decisions), 1))
    shifted = policy.apply(states, [1.0, 0.0], decisions, dose=0.05)
    for d, h in zip(decisions, shifted):
        print(f"Channel {d.effect:+d}  {d.reason:10s}  displacement {h[0]:+.2f}")
    assert np.array_equal(shifted[-1], states[-1])


if __name__ == "__main__":
    main()
