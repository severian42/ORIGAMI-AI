"""Verified order cutoffs and disjoint public intent lessons. No external calls."""

import sys, random, re, hashlib, json, sqlite3, unicodedata
from pathlib import Path
from time import perf_counter
from origami import Consequence, ConsequenceVerifier, boundary_pair

# Keep the old 6.3 class choices out of both development and new test streams.
OMIT = dict(
    bank={1, 24, 2, 3, 8, 35, 4, 60, 17, 31, 28, 53, 61, 71, 70, 74},
    clinc={0, 9, 6, 7, 3, 17, 10, 11, 4, 5, 12, 2, 14, 13, 18, 19},
)
NAMES = [
    "Amber",
    "Violet",
    "Red",
    "Green",
    "West",
    "East",
    "North",
    "South",
    "Harbor",
    "Forest",
    "Hills",
    "Park",
    "Fox",
    "Hare",
    "Wolf",
    "Bear",
    "Cedar",
    "Maple",
    "Pine",
    "Oak",
]


def norm(s):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).casefold())


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False)


def build_rules():
    rng = random.Random(673)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE rule (desk TEXT PRIMARY KEY, bound INT, rising INT)")
    try:
        for group in range(5):
            directions = rng.sample([True, False] * 2, 4)
            limits = rng.sample([5, 6, 7, 8, 9, 10, 11], 4)
            for i, (up, limit) in enumerate(zip(directions, limits)):
                desk = NAMES[4 * group + i]
                db.execute("INSERT INTO rule VALUES (?,?,?)", (desk, limit, int(up)))

                def verify(x):
                    return bool(
                        db.execute(
                            "SELECT CASE rising WHEN 1 THEN ?>=bound ELSE ?<=bound END FROM rule WHERE desk=?",
                            (x, x, desk),
                        ).fetchone()[0]
                    )

                def sensor(v):
                    return v if up else 16 - v

                def text(template, x):
                    return template.format(d=desk, x=x)

                teach = [
                    "{d} desk. This parcel weighs {x} kg. Accept?",
                    "Check {d} policy for a {x} kg parcel. Accept?",
                    "Destination {d}. Weight {x} kilograms. Approved?",
                ]
                guard = ["Desk {d} received a package weighing {x} kg. Approve it?"]
                unseen = [
                    "{d} desk. A parcel weighs {x} kg. Accept?",
                    "Process delivery for {d}. Weight is {x} kg. Authorized?",
                    "A box of {x} kilograms is headed to {d}. Allow this shipment?",
                    "At {d}, can I send a package that weighs {x} kg?",
                    "Weight in kg = {x}. Route = {d}. Clearance?",
                ]
                epoch = perf_counter()
                q = Consequence(
                    "weight", "The shipment is accepted.", "The shipment is rejected."
                )
                history = ConsequenceVerifier.capture_boundaries(
                    desk,
                    [q],
                    lambda _s, _a, x: verify(sensor(x)),
                    budget=5,
                    low=0,
                    high=16,
                )
                elapsed = perf_counter() - epoch

                def rows(templates):
                    pairs = []
                    for tpl in templates:

                        def render(u):
                            return text(tpl, sensor(u))

                        for gap in range(4):
                            threshold = history["limits"]["weight"]
                            u, v = threshold + gap, threshold - 1 - gap
                            assert verify(sensor(u)) and not verify(sensor(v))
                            pair = (
                                boundary_pair(history, "weight", render)
                                if gap == 0
                                else (render(u), render(v))
                            )
                            pairs.append(list(pair))
                    return pairs

                yield group, dict(
                    pairs=rows(teach),
                    checks=rows(guard),
                    edges=[0, 4, 8],
                    capture=history,
                    seconds=elapsed,
                    rule=[desk, limit, up],
                ), rows(unseen)
    finally:
        db.close()


def make(bank, clinc, out):
    import pyarrow.parquet as pq

    dest = Path(out)
    dest.mkdir(exist_ok=False, parents=True)
    used = set()
    provenance = {}
    for key, folder, label in (("bank", bank, "label"), ("clinc", clinc, "intent")):
        sets = []
        rng = random.Random(6740 + len(key))
        for split in ("train", "test"):
            (f,) = Path(folder).glob(split + "*.parquet")
            provenance[f.name + key] = hashlib.sha256(f.read_bytes()).hexdigest()
            items = {}
            for x in pq.read_table(f).to_pylist():
                s = " ".join(x["text"].split())
                k = norm(s)
                if k in used or not 4 <= len(k) or len(s) > 180:
                    continue
                used.add(k)
                items.setdefault(x[label], []).append(s)
            for items_list in items.values():
                rng.shuffle(items_list)
            sets.append(items)
        ids = [
            i
            for i in range(77 if key == "bank" else 150)
            if i not in OMIT[key]
            and len(sets[0].get(i, [])) >= 16
            and len(sets[1].get(i, [])) >= 20
        ]
        classes = rng.sample(ids, 40)
        for group in range(5):
            lessons = []
            audit = []
            for pos in range(group * 8, group * 8 + 8, 2):
                i, j = classes[pos : pos + 2]
                a, b = [list(zip(d[i], d[j])) for d in sets]
                lessons.append(
                    dict(pairs=a[:12], checks=a[12:16], edges=[], ids=[i, j])
                )
                audit.append(b[:20])
            save(dest / f"{key}{group}.json", lessons)
            save(dest / f"{key}{group}-audit.json", audit)
    rules = list(build_rules())
    for group in range(5):
        save(dest / f"rules{group}.json", [x for g, x, _ in rules if g == group])
        save(dest / f"rules{group}-audit.json", [x for g, _, x in rules if g == group])
    save(dest / "sources.json", provenance)
    for prefix in ("rules", "bank", "clinc"):
        for j in range(5):
            s = prefix + str(j)
            inputs = json.loads((dest / (s + ".json")).read_text())
            audit = json.loads((dest / (s + "-audit.json")).read_text())
            flat = [
                norm(t) for r in inputs for p in r["pairs"] + r["checks"] for t in p
            ] + [norm(t) for g in audit for p in g for t in p]
            assert len(set(flat)) == len(flat) == 288, s


if __name__ == "__main__":
    make(*sys.argv[1:])
