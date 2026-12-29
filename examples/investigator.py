"""Find a missing report requirement, then format the verified contrast for Evolve."""

import sqlite3
from origami import Investigator


def report(rows, matches, *, preserve):
    join = "LEFT JOIN" if preserve else "INNER JOIN"
    db = sqlite3.connect(":memory:")
    try:
        for name, seq in [("r", rows), ("m", matches)]:
            db.execute("create table " + name + "(k integer)")
            db.executemany("insert into " + name + " values (?)", [(v,) for v in seq])
        query = "select r.k from r " + join + " m using(k) order by r.rowid,m.rowid"
        return [v for (v,) in db.execute(query)]
    finally:
        db.close()


def main():
    tests = {"one": ([7], [7]), "many": ([7], [7, 7]), "missing": ([7], [9])}
    task = Investigator(
        {
            "inner": dict(one=[7], many=[7, 7], missing=[]),
            "outer": dict(one=[7], many=[7, 7], missing=[7]),
            "filter": dict(one=[7], many=[7], missing=[]),
        },
        budget=2,
    )
    resolved = task.run(lambda k: report(*tests[k], preserve=True))
    print(resolved.report())
    assert resolved.rule == "outer"
    key = task.contrast("inner", "outer").key
    prompts = [
        f"Rows [7], matches [9]. Emit keys once per match. {policy} unmatched rows."
        for policy in ("Drop", "Keep")
    ]
    rows = task.teaching_pair(
        key,
        "inner",
        "outer",
        pair="missing-7",
        prompts=prompts,
        replies=[report(*tests[key], preserve=flag) for flag in (False, True)],
    )
    print(rows)
    return rows


if __name__ == "__main__":
    main()
