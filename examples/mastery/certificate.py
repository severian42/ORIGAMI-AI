"""Independent finite verification of the signed compass identification problem.

No LM, learned scores or training records. Enumerate the labelled grids directly.
"""

from itertools import product, permutations, combinations
from collections import Counter
import json


def check(b):
    if not b:
        raise ArithmeticError("Invalid certificate")


def sign(z):
    return (z > 0) - (z < 0)


def mappings():
    points = set(product(range(-1, 2), repeat=2)) - {(0, 0)}
    # Involution i -> 8-i. No knowledge of which of the eight physical directions i denotes.
    for vectors in permutations(sorted(points), 4):
        rest = tuple((-a, -b) for a, b in vectors[::-1])
        if set(vectors + rest) == points:
            yield vectors + ((0, 0),) + rest


def answer(m, path):
    return m.index(tuple(sign(sum(m[i][axis] for i in path)) for axis in (0, 1)))


def verify():
    all_questions = list(combinations(range(9), 2))
    tables = {}
    for m in mappings():
        t = tuple(answer(m, p) for p in all_questions)
        tables.setdefault(t, []).append(m)
    check(len(tables) == 48 and all(len(v) == 8 for v in tables.values()))
    for group in tables.values():
        # An axis permutation and two sign flips preserve every sum, including longer paths.
        base = group[0]
        orbit = {
            tuple((s * v[ix], t * v[1 - ix]) for v in base)
            for ix in (0, 1)
            for s, t in product((-1, 1), repeat=2)
        }
        check(orbit == set(group))
    informative = [
        j for j in range(len(all_questions)) if len({r[j] for r in tables}) > 1
    ]
    check(
        len(informative) == 24
        and all(
            sorted(Counter(r[j] for r in tables).values()) == [8] * 6
            for j in informative
        )
    )

    def partitions(cols):
        return Counter(tuple(row[i] for i in cols) for row in tables)

    best = None
    capacities = Counter()
    singletons = Counter()
    witness = None
    for cols in combinations(informative, 3):
        groups = partitions(cols)
        capacities[len(groups)] += 1
        exact = sum(n == 1 for n in groups.values())
        singletons[exact] += 1
        if best is None or (len(groups), exact) > best[:2]:
            best = (len(groups), exact, cols)
    check(sum(capacities.values()) == 2024 and best[0] < 48)
    first = next(
        cols for cols in combinations(informative, 4) if len(partitions(cols)) == 48
    )

    def tree(rows, depth):
        if len(rows) == 1:
            return 0
        if depth == 0 or len(rows) > 6**depth:
            return None
        for c in informative:
            arms = {}
            for r in rows:
                arms.setdefault(r[c], []).append(r)
            if len(arms) < 2:
                continue
            sub = [tree(group, depth - 1) for group in arms.values()]
            if all(v is not None for v in sub):
                return len(rows) + sum(sub)
        return None

    check(tree(list(tables), 2) is None)
    work = tree(list(tables), 3)
    check(work is not None)
    cols = best[2]
    for a, b in combinations(tables, 2):
        if all(a[j] == b[j] for j in cols):
            j = next(k for k in informative if a[k] != b[k])
            witness = dict(
                same=[[*all_questions[k], a[k]] for k in cols],
                grids=[tables[r][0] for r in (a, b)],
                disagreement=[*all_questions[j], a[j], b[j]],
            )
            break
    check(witness is not None)
    return dict(
        grids=384,
        classes=48,
        adaptive_worst=3,
        adaptive_total=work,
        fixed_worst=4,
        partitions=dict(capacities),
        identified=dict(singletons),
        best_fixed=[all_questions[j] for j in cols],
        sufficient=[all_questions[j] for j in first],
        witness=witness,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
