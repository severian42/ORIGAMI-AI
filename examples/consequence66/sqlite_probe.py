"""Natural-language axis selection and exact integer probe construction."""

import random, sqlite3
from origami import Consequence
from origami.evolve.consequence import _discover, _refine

# Each set has one description per axis. Match by meaning, not by position.
CUES = [
    [
        "Customers must now be more satisfied",
        "Reviews have to be more positive",
        "Poor user ratings are less tolerated",
        "Buyers need to give better feedback",
        "Higher scores from shoppers are expected",
        "Shoppers must be happier",
    ],
    [
        "Bigger inventories are now required",
        "Sellers must have more units on hand",
        "Warehouses need a larger supply",
        "More items must be in stock",
        "More goods must be available immediately",
        "A deeper reserve of units is necessary",
    ],
    [
        "A longer history of sales is now needed",
        "Additional completed orders are needed",
        "Vendors must have sold more items",
        "A better track record of purchases is needed",
        "More completed transactions are necessary",
        "Shops need additional past sales",
    ],
    [
        "Longer coverage against defects is required",
        "Suppliers must guarantee repairs for longer",
        "The warranty must cover additional months",
        "The replacement guarantee runs for longer",
        "Defective goods must be covered for longer",
        "More months of free repairs are required",
    ],
]
NAMES = ["customer rating", "stock level", "sales count", "warranty period"]


def fixtures():
    rng = random.Random(6681)
    for i in range(32):
        axis = i % 4
        old = [rng.randint(1, 30) for _ in range(4)]
        new = old[:]
        left = "The catalog uses the standard eligibility rules for all products."
        right = "The catalog keeps the same eligibility criteria for every product."
        if i < 24:
            new[axis] += 1
            right = CUES[axis][i // 4] + ". All other eligibility rules stay in place."
        perm = list(range(4))
        rng.shuffle(perm)
        axes = [
            Consequence(
                str(j),
                f"The minimum {NAMES[v]} has risen.",
                f"The minimum {NAMES[v]} remains the same.",
            )
            for j, v in enumerate(perm)
        ]
        if rng.randrange(2):
            old, new = new, old
            left, right = right, left
        yield (left, right, axes), dict(case=i, perm=perm, thresholds=[old, new])


class Catalog:
    """Only parameter values enter a fixed query. Neither model text nor SQL fragments are run."""

    def __init__(self, fixture):
        self.f = fixture
        self.db = sqlite3.connect(":memory:")

    def close(self):
        self.db.close()

    def __call__(self, left, right, axis, point):
        values = [31] * 4
        values[self.f["perm"][int(axis.key)]] = point
        query = "SELECT 1 WHERE ?1>=?5 AND ?2>=?6 AND ?3>=?7 AND ?4>=?8"
        return [
            bool(self.db.execute(query, (*values, *bounds)).fetchone())
            for bounds in self.f["thresholds"]
        ]


def run(reader):
    for args, fixture in fixtures():
        panel = reader.measure(*args)
        check = Catalog(fixture)
        try:
            truth = [
                [q.key, x]
                for q in args[2]
                for x in range(32)
                if len(set(check(*args[:2], q, x))) == 2
            ]
            policies = {
                p: _discover(panel, check, 10, 0, 31, p)
                for p in (
                    "adaptive",
                    "surface",
                    "inverse",
                    "forward",
                    "contrast",
                    "independent",
                )
            }
            policies["fixed"] = _refine(args[:2], args[2], check, 10, 0, 31, "fixed")
            order = policies["adaptive"]["order"]
            # Static spaced inspections on the same two preferred axes.
            trials = []
            for key in order[:2]:
                for x in (5, 10, 15, 20, 25):
                    result = check(*args[:2], args[2][int(key)], x)
                    trials.append(dict(axis=key, point=x, observed=result))
                    if result[0] != result[1]:
                        break
                if trials[-1]["observed"][0] != trials[-1]["observed"][1]:
                    break
            t = trials[-1]
            policies["grid"] = dict(
                steps=trials,
                spent=len(trials),
                witness=(
                    [t["axis"], t["point"]] if len(set(t["observed"])) == 2 else None
                ),
            )
            yield dict(fixture=fixture, panel=panel, truth=truth, policies=policies)
        finally:
            check.close()
