"""Prepare private inputs from the official local BANKING77 parquet files."""

import argparse, json, hashlib, random, re, unicodedata
from pathlib import Path

# The same parent always precedes the three targets in its row. Labels never overlap.
BLOCKS = (
    ((25, 26), ((45, 46), (19, 15), (16, 20))),
    ((27, 48), ((59, 47), (5, 6), (56, 57))),
    ((41, 42), ((49, 44), (68, 69), (22, 18))),
    ((40, 38), ((37, 43), (14, 72), (11, 12))),
)
SEEDS = (113, 287)


def key(x):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", x).casefold())


def prepare(root, folder):
    import pyarrow.parquet as pq

    folder.mkdir(exist_ok=False, parents=True, mode=0o700)
    ids = [k for parent, targets in BLOCKS for pair in (parent, *targets) for k in pair]
    assert len(set(ids)) == len(ids)
    pool = {}
    seen = set()
    meta = {}
    for role in ("train", "test"):
        (path,) = root.glob(role + "*.parquet")
        rows = pq.read_table(path).to_pylist()
        meta[role] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert len(rows) == dict(train=10003, test=3080)[role]
        for i, r in enumerate(rows):
            k = r["label"]
            q = " ".join(r["text"].split())
            if k in ids and key(q) not in seen and 3 <= len(q) <= 210:
                seen.add(key(q))
                pool.setdefault((role, k), []).append((i, q))
    for items in pool.values():
        random.Random(6107).shuffle(items)
    for seed in SEEDS:
        train = {}
        final = {}
        for block, (parent, targets) in enumerate(BLOCKS):
            for t, pair in enumerate((parent, *targets)):
                name = f"b{block}s{t}"
                flip = t > 0 and seed == SEEDS[1]
                labels = ("B", "A") if flip else ("A", "B")
                info = dict(
                    name=name,
                    labels=list(pair),
                    codes=labels,
                    parent=f"b{block}s0" if t else None,
                )

                def batch(part, start, count):
                    data = []
                    for j in range(start, start + count):
                        group = []
                        for k, y in zip(pair, labels):
                            ix, text = pool[part, k][j]
                            group.append(
                                dict(
                                    prompt=f"Support: {text}\nQueue:",
                                    answer=y,
                                    group=f"{name}-{part}-{j}",
                                    row=ix,
                                )
                            )
                        random.Random(901 + j + block).shuffle(group)
                        data.extend(group)
                    return data

                train[name] = dict(
                    info,
                    verifier="exact",
                    teach=batch("train", 0, 10 if t else 16),
                    practice=batch("train", 16, 4),
                    dev=batch("train", 20, 8),
                )
                if t:
                    final[name] = batch("test", 0, 24)
        for role, data in (("lessons", train), ("external", final)):
            (folder / f"{role}-{seed}.json").write_text(
                json.dumps(data, sort_keys=True)
            )
    (folder / "provenance.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parquet", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prepare(args.parquet, args.out)
