"""Local-only preparation. Keep questions and answers out of the package."""

import argparse, json, random, re, unicodedata, hashlib
from pathlib import Path

BLOCKS = [
    [(9, 14), (54, 10), (21, 30), (39, 13)],
    [(23, 0), (36, 73), (32, 76), (7, 50)],
    [(52, 51), (63, 34), (66, 67), (58, 62)],
]


# All 24 Banking77 IDs are disjoint from the 6.1 panel.
def normalize(x):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", x).casefold())


def prepare(banking, hotpot, sst, out):
    import pyarrow.parquet as pq

    out.mkdir(exist_ok=False, parents=True, mode=0o700)
    rng = random.Random(6202)
    digests = {}
    seen = set()

    def read(path):
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return (
            pq.read_table(path).to_pylist()
            if path.suffix == ".parquet"
            else json.loads(path.read_bytes())
        )

    def pool(records):
        result = {}
        for y, s in records:
            s = " ".join(s.split())
            key = normalize(s)
            if 4 <= len(s) <= 178 and len(key) >= 4 and key not in seen:
                result.setdefault(y, []).append(s)
                seen.add(key)
        for col in result.values():
            rng.shuffle(col)
        return result

    bank = {}
    for role in ("train", "test"):
        (path,) = banking.glob(role + "*.parquet")
        bank[role] = pool((r["label"], r["text"]) for r in read(path))
    lessons = {}
    test = {}

    def make(name, t, u, flip=False):
        def ordered(pair):
            return list(reversed(pair)) if flip else list(pair)

        train = [ordered(p) for p in list(zip(*t))[:20]]
        audit = [ordered(p) for p in list(zip(*u))[:20]]
        if len(train) != 20 or len(audit) != 20:
            raise ValueError("Missing cases in " + name)
        lessons[name] = dict(teach=train[:12], checks=train[12:])
        test[name] = audit

    for i, block in enumerate(BLOCKS):
        for j, ids in enumerate(block):
            make(
                f"bank{i}{j}",
                *[tuple(bank[k][y] for y in ids) for k in ("train", "test")],
                flip=(i + j) % 2,
            )
    # Reused local sentiment slice. Only the external half uses the test field.
    d = read(sst)

    def sentiment(keys):
        r = pool((x[2], x[1]) for k in keys for x in d[k])
        return (r[1], r[0])

    make("review", sentiment(("practice", "seed", "cal")), sentiment(("test",)))
    hp = pool((x["type"], x["question"]) for x in read(hotpot))
    h = tuple(hp[k] for k in ("comparison", "bridge"))
    make("question", h, tuple(v[50:] for v in h))

    def roles(start, alternate):
        pairs = []
        for j in range(start, start + 20):
            a, b = rng.sample(
                ["Ira", "Ari", "Bo", "Zoe", "Kit", "Lee", "Kai", "Min"], 2
            )
            if alternate:
                x = f"File {j} went from {a} to {b}. Who sent it? Was it "
            else:
                x = f"File {j}: {a} sent a copy to {b}. Was the sender "
            pairs.append((x + a + "?", x + b + "?"))
        return tuple(zip(*pairs))

    make("sender", roles(10, False), roles(70, True))

    def edits(start, alternate):
        pairs = []
        for j in range(start, start + 20):
            x, y = rng.sample(
                ["amber", "teal", "crimson", "white", "orange", "silver"], 2
            )
            if alternate:
                q = f"Slot {j} used to be {x}. It is now {y}. Is the current color "
            else:
                q = f"Slot {j}: replace {x} with {y}. Is the new color "
            pairs.append((q + y + "?", q + x + "?"))
        return tuple(zip(*pairs))

    make("edit", edits(10, False), edits(70, True), True)
    for k, v in (("lessons", lessons), ("sealed", test), ("digests", digests)):
        (out / f"{k}.json").write_text(json.dumps(v, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("banking", "hotpot", "sst", "out"):
        p.add_argument(k, type=Path)
    prepare(**vars(p.parse_args()))
