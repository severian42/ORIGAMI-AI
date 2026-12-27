"""Prospective relative-direction test. Independent SQLite balances under two journals."""

from pathlib import Path
import sys, time, random, json, sqlite3
import numpy as np
from origami import ConsequenceVerifier, Consequence
from origami.evolve.consequence import _search, _digest, _PRIOR, _sigmoid
from study import save
from data import copa

# Each sentence describes a single completed unit movement from X to Y.
PATTERNS = """X gave Y the Z
X handed the Z to Y
Y got the Z from X
Y received the Z from X
X sent the Z to Y
The Z went from X to Y
Y took the Z from X
The Z was passed to Y by X
X surrendered the Z to Y
Y accepted the Z from X
X passed Y the Z
Y was given the Z by X
X delivered the Z to Y
Y collected the Z from X
The Z left X and reached Y
X transferred the Z to Y
Y acquired the Z from X
X presented Y with the Z
The Z was donated by X to Y
Y was handed the Z by X
X turned the Z over to Y
Y obtained the Z from X
X gifted the Z to Y
Y inherited the Z from X""".splitlines()
ITEMS = "ticket coin key ring stamp necklace watch medal notebook pencil map postcard cup glass plate fork umbrella scarf hat glove book pen toy ball".split()
NAMES = [
    ("Mira", "Daniel"),
    ("Pete", "Eve"),
    ("Kay", "Omar"),
    ("Ben", "Hana"),
    ("Inez", "Tim"),
    ("John", "Maria"),
]


def ledger_cases():
    for bank, (a, b) in enumerate(NAMES):
        names = (a, b)
        rng = random.Random(6677 + bank)
        items = ITEMS[bank * 4 : bank * 4 + 4]
        patterns = PATTERNS[bank * 4 : bank * 4 + 4]

        def describe(recipients):
            return " ".join(
                s.replace("X", names[1 - y]).replace("Y", names[y]).replace("Z", item)
                + "."
                for s, y, item in zip(patterns, recipients, items)
            )

        questions = [
            Consequence(
                item,
                f"{a} now has more of this item than {b}.",
                f"{b} now has more of this item than {a}.",
                context=f"Consider the {item}.",
            )
            for item in items
        ]
        rng.shuffle(questions)
        seed = rng.sample([0, 0, 1, 1], 4)
        for reverse in (0, 1):
            before = [x ^ reverse for x in seed]
            for idx in range(4):
                after = before.copy()
                after[idx] ^= 1
                yield dict(
                    bank=bank,
                    items=items,
                    slot=idx,
                    mirror=reverse,
                    people=names,
                    before=before,
                    after=after,
                ), (describe(before), describe(after), questions)


def balances(row):
    con = sqlite3.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE inventory (branch INT, item TEXT, person TEXT, qty INT)"
        )
        for branch, receipt in enumerate((row["before"], row["after"])):
            for item, to in zip(row["items"], receipt):
                con.executemany(
                    "INSERT INTO inventory VALUES(?,?,?,1)",
                    [(branch, item, p) for p in row["people"]],
                )
                src, dst = row["people"][1 - to], row["people"][to]
                for person, amount in ((src, -1), (dst, 1)):
                    con.execute(
                        "UPDATE inventory SET qty=qty+? WHERE branch=? AND item=? AND person=?",
                        (amount, branch, item, person),
                    )
        return {
            item: [
                bool(
                    con.execute(
                        "SELECT qty>1 FROM inventory WHERE branch=? AND item=? AND person=?",
                        (branch, item, row["people"][0]),
                    ).fetchone()[0]
                )
                for branch in (0, 1)
            ]
            for item in row["items"]
        }
    finally:
        con.close()


def evaluate(r, row, args):
    panel = r.measure(*args)
    predictions = {}
    # All four forecasts precede the ledger read. Ties earn no credit.
    for x in panel["options"]:
        v = np.asarray(x["features"]) @ np.asarray(panel["bank"])
        p = _sigmoid(v) @ _PRIOR
        predictions[x["probe"]["key"]] = dict(
            scores=p.tolist(), deltas=(v[0] - v[1]).tolist()
        )
    truth = balances(row)
    trials = {
        k: _search(panel, lambda l, s, q: truth[q.key], 2, k)
        for k in (
            "adaptive",
            "static",
            "independent",
            "order",
            "forward",
            "pooled",
            "inverse",
            "contrast",
            "surface",
        )
    }
    # Strong structural rival given clause boundaries. Pick the changed clause.
    one, two = [s.split(". ") for s in args[:2]]
    changed = next(s for s, t in zip(one, two) if s != t)
    key = next(
        item for item in row["items"] if item in changed.replace(".", "").split()
    )
    return dict(
        **row,
        panel=panel,
        forecasts=predictions,
        truth=truth,
        policies=trials,
        structural=[
            key,
            changed.index(row["people"][0]) > changed.index(row["people"][1]),
        ],
    )


def run(source, dest, qwen, smol):
    root = Path(dest)
    for name, model in (("qwen", qwen), ("smol", smol)):
        with ConsequenceVerifier(model, backend="mlx") as reader:
            fit = reader.calibrate(copa(source, "train"))
            assert _digest(fit) == _digest(
                json.loads((root / (name + "-fit.json")).read_text())["calibration"]
            )
            t = time.perf_counter()
            rows = [evaluate(reader, x, y) for x, y in ledger_cases()]
            save(
                root / (name + "-ledger.json"),
                dict(rows=rows, seconds=time.perf_counter() - t),
            )
            print(name, len(rows), time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
