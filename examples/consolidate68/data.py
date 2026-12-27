"""Local paired courses distinct from the 6.7 test classes."""

from pathlib import Path
import sys, json, random, importlib.util

spec = importlib.util.spec_from_file_location(
    "memory_data", Path(__file__).resolve().parents[1] / "memory67/data.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def make(bank, clinc, out):
    import pyarrow.parquet as pq

    root = Path(out)
    old.make(bank, clinc, root / "prior")
    rng = random.Random(6803)
    used = set()
    lessons = {}

    def load(name):
        return json.loads((root / "prior" / (name + ".json")).read_text())

    for family, folder, label, cap in [
        ("bank", bank, "label", 77),
        ("clinc", clinc, "intent", 150),
    ]:
        excluded = old.OMIT[family] | {
            i for g in range(5) for a in load(family + str(g)) for i in a["ids"]
        }
        for g in range(5):
            for row in load(family + str(g)):
                used.update(
                    old.norm(q) for p in row["pairs"] + row["checks"] for q in p
                )
            used.update(
                old.norm(t)
                for row in load(family + str(g) + "-audit")
                for p in row
                for t in p
            )
        sets = []
        for split in ("train", "test"):
            (f,) = Path(folder).glob(split + "*.parquet")
            by = {}
            for r in pq.read_table(f).to_pylist():
                s = " ".join(r["text"].split())
                if (
                    r[label] in excluded
                    or r[label] >= cap
                    or old.norm(s) in used
                    or len(old.norm(s)) < 4
                    or len(s) > 180
                ):
                    continue
                used.add(old.norm(s))
                by.setdefault(r[label], []).append(s)
            for rows in by.values():
                rng.shuffle(rows)
            sets.append(by)
        ids = sorted(
            i
            for i in sets[0]
            if len(sets[0][i]) >= 16 and len(sets[1].get(i, [])) >= 20
        )
        rng.shuffle(ids)
        print(family, len(ids))
        lessons[family] = []
        for i, j in zip(ids[::2], ids[1::2]):
            train, test = [list(zip(d[i], d[j])) for d in sets]
            lessons[family].append(
                (
                    dict(
                        source=family,
                        ids=[i, j],
                        pairs=train[:12],
                        checks=train[12:16],
                        edges=[],
                    ),
                    test[:20],
                )
            )

    def pack(name, rows):
        train, test = zip(*rows)
        assert len(rows) == 8
        assert (
            len(
                {
                    old.norm(t)
                    for h, u in rows
                    for p in h["pairs"] + h["checks"] + u
                    for t in p
                }
            )
            == 576
        )
        old.save(root / (name + ".json"), train)
        old.save(root / (name + "-audit.json"), test)

    def prior(name):
        return list(
            zip(
                [dict(source=name[:-1], **g) for g in load(name)], load(name + "-audit")
            )
        )

    pack("intent0", prior("bank0") + prior("clinc0"))
    pack("mixed0", prior("rules0") + prior("bank0")[:2] + prior("clinc0")[:2])
    pack("stall", prior("rules1") + prior("bank1")[:2] + prior("clinc1")[:2])
    # New services. Reuse the monotone generator with new names, order and cutoffs.
    old.NAMES[:] = ["Station" + chr(65 + i) for i in range(20)]
    rng.shuffle(old.NAMES)
    import types

    old.random = types.SimpleNamespace(Random=lambda _: random.Random(6879))
    rules = list(old.build_rules())
    for i in range(1, 5):
        pack(
            f"intent{i}",
            [lessons["bank"].pop() for _ in range(2)]
            + [lessons["clinc"].pop() for _ in range(6)],
        )
        block = [(dict(source="rules", **g), a) for j, g, a in rules if j == i]
        pack(f"mixed{i}", block + [lessons["clinc"].pop() for _ in range(4)])


if __name__ == "__main__":
    make(*sys.argv[1:])
