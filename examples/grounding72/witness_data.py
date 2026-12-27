"""Reserve additional, disjoint alternative descriptions for the follow-up."""

import sys, random, hashlib, json
from pathlib import Path
from data import load, norm


def extra(bank, clinc, old, prior, last, v71, panels, out):
    import pyarrow.parquet as pq

    out.mkdir(exist_ok=False)
    seen = set()

    def visit(v):
        if isinstance(v, str):
            seen.add(norm(v))
        if isinstance(v, dict):
            for x in v.values():
                visit(x)
        if isinstance(v, list):
            for x in v:
                visit(x)

    for path in [old, prior, last, v71, panels]:
        for f in path.rglob("*.json"):
            visit(load(f))
    r = random.Random(72515)
    result = {}
    for group, folder, col, limit in [
        ("left", bank, "label", 77),
        ("right", clinc, "intent", 150),
    ]:
        (f,) = folder.glob("train*.parquet")
        assert (
            hashlib.sha256(f.read_bytes()).hexdigest()
            in load(panels / "inputs.json")["sources"]
        )
        sets = {}
        for row in pq.read_table(f).to_pylist():
            text = " ".join(row["text"].split())
            if (
                norm(text) in seen
                or len(norm(text)) < 5
                or len(text) > 180
                or row[col] >= limit
            ):
                continue
            seen.add(norm(text))
            sets.setdefault(row[col], []).append(text)
        for bucket in sets.values():
            r.shuffle(bucket)
        for field in [group] if group == "left" else ["right", "destination"]:
            for tag in ("0", "1"):
                ids = load(v71 / (tag + "truth.json"))["topics"][field]
                pool = []
                for i in ids:
                    a = sets.get(i, [])
                    pool.append(
                        [
                            (a[j] if j < len(a) else None)
                            for j in range(2 if field == "destination" else 3)
                        ]
                    )
                if field == "destination":
                    for a, b in zip(
                        pool, load(panels / "natural.json")[tag + field], strict=True
                    ):
                        a.append(b[0])
                result[tag + field] = pool
                print(
                    tag, field, [sum(u is not None for u in col) for col in zip(*pool)]
                )
    (out / "extra.json").write_text(json.dumps(result))


if __name__ == "__main__":
    extra(*map(Path, sys.argv[1:]))
