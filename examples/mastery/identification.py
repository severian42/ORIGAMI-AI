"""Verify the library against independent grids, explicit nonadaptive and learning controls."""

import json
from itertools import product
from collections import Counter
import numpy as np
from certificate import verify, mappings, answer, check
from origami.evolve import RelationSpace


def run():
    proof = verify()
    labels = list(map(str, range(9)))
    space = RelationSpace.compass(dict(zip(labels, reversed(labels))))
    triples = list(product(range(9), repeat=3))
    ids = np.array(triples)
    unseen = np.eye(9)[ids].sum(1)
    seen = set()
    stats = Counter()

    def name(p):
        return tuple(labels[i] for i in p)

    for m in mappings():
        expected = np.array([answer(m, p) for p in triples])
        tag = tuple(expected.tolist())
        if tag in seen:
            continue
        seen.add(tag)

        def oracle(q):
            return str(answer(m, list(map(int, q))))

        session = space.session().teach(oracle, budget=3)
        check(session.remaining == 1)
        code = session.compile()
        check(np.array_equal(code.predict(ids), expected))
        stats["triples"] += len(ids)
        stats["reviews"] += len(session.trace)
        # Augment verified observations with reversals, one-edge identities and cancellations.
        samples = [(i,) for i in range(9)] + [(i, 8 - i) for i in range(9)]
        for row in session.trace:
            i, j = map(int, row["path"])
            samples.extend([(i, j), (8 - i, 8 - j)])
        x = np.array([np.eye(9)[list(p)].sum(0) for p in samples])
        y = np.eye(9)[[answer(m, p) for p in samples]]

        def kernel(a, b):
            return np.exp(-0.5 * ((a[:, None] - b) ** 2).sum(2))

        ridge = kernel(unseen, x) @ np.linalg.solve(
            kernel(x, x) + 0.01 * np.eye(len(x)), y
        )
        stats["ridge_hits"] += int((ridge.argmax(1) == expected).sum())
        for policy in ("greedy", "first", "minimax"):
            t = space.session().teach(oracle, budget=3, policy=policy)
            stats[policy] += int(t.remaining == 1)
        for k in ("best_fixed", "sufficient"):
            t = space.session()
            for p in proof[k]:
                t.observe(name(p), oracle(name(p)))
            stats[k] += int(t.remaining == 1)
        # Destroy the pairing between the first observation and the world.
        t = space.session()
        q = t.ask()
        wrong = next(k for k in t.alternatives(q) if k != oracle(q))
        t.observe(q, wrong).teach(oracle, budget=2)
        stats["incorrect_review_detected"] += int(t.blocked)
        stats["incorrect_review_resolved"] += int(t.remaining == 1)
    check(len(seen) == len(space) == stats["sufficient"] == stats["minimax"] == 48)
    check(stats["best_fixed"] == max(proof["identified"]))
    stats["random_fixed_identified"] = sum(
        count * n for n, count in proof["identified"].items()
    )
    stats["random_fixed_total"] = len(space) * sum(proof["identified"].values())
    return dict(sorted(stats.items()))


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
