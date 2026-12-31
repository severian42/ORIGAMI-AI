"""Find a teaching example for count versus sum. Uses only local SQLite and NumPy."""

import sqlite3

from origami.evolve import consequence_profile, find_witness


def python_rules(rows):
    return len(rows), sum(rows)


def sqlite_rules(rows):
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE delivery(units INTEGER NOT NULL)")
        db.executemany("INSERT INTO delivery VALUES (?)", [(n,) for n in rows])
        return db.execute("SELECT COUNT(*), SUM(units) FROM delivery").fetchone()
    finally:
        db.close()


if __name__ == "__main__":
    trials = [(1, 1), (3, 7, 9), (3, 7)]
    witness = find_witness(
        trials, predict=python_rules, verify=sqlite_rules, cost=len, budget=3
    )
    assert witness is not None
    print("Selected quantities", trials[witness.index])
    print("Deliveries and total units", witness.outcomes)
    # This answer must come from a trusted specification or observation.
    intended = witness.resolve(observed=10)
    assert intended == 1 and witness.resolve(observed=9) is None
    print("Verified rule", ("count", "sum")[intended])

    # Illustrative scores on two NEW requests, each shown alone in two formats.
    # With quantities (4, 5, 6), the actions return 3 and 15 respectively.
    before = [[[[3, 1], [3, 1]], [[3, 1], [3, 1]]]]
    after = [[[[3, 1], [3, 1]], [[1, 3], [1, 3]]]]
    results = [[[3, 1], [3, 1]]]  # result columns correspond to 3 and 15
    case = consequence_profile(
        before_actions=before,
        after_actions=after,
        before_results=results,
        after_results=results,
        answers=[[0, 1]],
        outcomes=[[0, 1]],
    )[0]
    print("Operation decisions correct", case.correct_actions, "of 4")
    print("Observed outcomes correct", case.correct_results, "of 2")
    print("Acquired", case.acquired)
    assert case.recovered_order and not case.acquired
