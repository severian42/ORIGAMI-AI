"""Disjoint concepts and response books for the prospective concept consistency test."""

import random, sys, json, hashlib
from pathlib import Path
from data import load, norm


def build(bank, clinc, old, prior, last, base):
    import pyarrow.parquet as pq

    out = base / "transfer"
    out.mkdir(exist_ok=False)
    book = base / "sources/panel71"
    seen = set()

    def visit(x):
        if isinstance(x, str):
            seen.add(norm(x))
        if isinstance(x, list):
            for v in x:
                visit(v)
        if isinstance(x, dict):
            for v in x.values():
                visit(v)

    for folder in (old, prior, last, book, base / "panels"):
        for f in sorted(folder.rglob("*.json")):
            visit(load(f))
    visit(load(base / "extra/extra.json"))
    rng = random.Random(728129)
    schedule = {
        "train": 16,
        "dev": 3,
        "confirm": 3,
        "protect": 3,
        "new": 6,
        "learned": 6,
    }
    blocks = {"skill": {}, **{k: {} for k in schedule}}
    topics = {}
    for field, path, col, bound in [
        ("left", bank, "label", 77),
        ("right", clinc, "intent", 150),
    ]:
        prior_ids = {
            i
            for j in "01"
            for key, g in load(book / (j + "truth.json"))["topics"].items()
            if (key == "left") == (field == "left")
            for i in g
        }
        table = {}
        for part in ("train", "test"):
            (f,) = path.glob(part + "*.parquet")
            assert (
                hashlib.sha256(f.read_bytes()).hexdigest()
                in load(base / "panels/inputs.json")["sources"]
            )
            for row in pq.read_table(f).to_pylist():
                x = " ".join(row["text"].split())
                if (
                    len(x) > 180
                    or len(norm(x)) < 5
                    or norm(x) in seen
                    or row[col] >= bound
                    or row[col] in prior_ids
                ):
                    continue
                seen.add(norm(x))
                table.setdefault(row[col], []).append(x)
        for bucket in table.values():
            rng.shuffle(bucket)
        ids = sorted(i for i, v in table.items() if len(v) >= 53)
        rng.shuffle(ids)
        for role, size in (
            [("left", 24)] if field == "left" else [("destination", 4), ("right", 24)]
        ):
            width = (
                40
                if role == "destination" and sum(len(table[i]) >= 77 for i in ids) >= 4
                else 16
            )
            used = [i for i in ids if len(table[i]) >= width + 37][:size]
            assert len(used) == size and not set(used) & prior_ids
            topics[role] = used
            ids = [i for i in ids if i not in used]
            c = 0
            for key, num in dict(skill=width, **schedule).items():
                blocks[key][role] = [table[i][c : c + num] for i in used]
                c += num
    policies = [
        [
            [[rng.sample(range(4), 4) for _ in range(6)] for _ in range(2)],
            rng.sample(range(4), 4),
        ]
        for _ in range(2)
    ]
    for k, d in blocks.items():
        (out / ("0" + k + ".json")).write_text(json.dumps(d))
        print(k, sum(sum(map(len, z)) for z in d.values()))
    (out / "0truth.json").write_text(json.dumps(dict(topics=topics, policies=policies)))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
