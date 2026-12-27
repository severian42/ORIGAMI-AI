"""Rebuild disjoint teaching and audit prompts locally. Never fetch data."""

import json, sys, random, unicodedata, re, hashlib
from pathlib import Path


def norm(s):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).casefold())


def make(bank, clinc, panels68, out):
    import pyarrow.parquet as pq

    used = set()
    history = Path(panels68)
    if (
        not (history / "intent4-audit.json").is_file()
        or not (history / "prior" / "bank4.json").is_file()
    ):
        raise ValueError("Build the 6.8 exclusions first")
    for p in history.rglob("*.json"):
        data = json.loads(p.read_text())
        for g in data if isinstance(data, list) else []:
            pairs = (g["pairs"] + g["checks"]) if isinstance(g, dict) else g
            used.update(norm(t) for pair in pairs for t in pair)
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    rng = random.Random(69001)
    files = {}
    for family, folder, key, limit in [
        ("bank", bank, "label", 77),
        ("clinc", clinc, "intent", 150),
    ]:
        splits = []
        for split in ("train", "test"):
            (f,) = Path(folder).glob(split + "*.parquet")
            files[family + split] = hashlib.sha256(f.read_bytes()).hexdigest()
            by = {}
            for item in pq.read_table(f).to_pylist():
                s = " ".join(item["text"].split())
                k = norm(s)
                if len(s) > 180 or len(k) < 4 or k in used or item[key] >= limit:
                    continue
                used.add(k)
                by.setdefault(item[key], []).append(s)
            for group in by.values():
                rng.shuffle(group)
            splits.append(by)
        ids = [
            k
            for k in range(limit)
            if len(splits[0].get(k, [])) >= 16 and len(splits[1].get(k, [])) >= 8
        ]
        rng.shuffle(ids)
        print(family, "eligible", len(ids))
        for i in range(5):
            learn = []
            audit = []
            for _ in range(4):
                a, b = ids.pop(), ids.pop()
                train, test = [list(zip(d[a], d[b])) for d in splits]
                learn.append(
                    dict(classes=[a, b], pairs=train[:12], checks=train[12:16])
                )
                audit.append(test[:8])
            (out / f"{family}{i}.json").write_text(json.dumps(learn))
            (out / f"{family}{i}-audit.json").write_text(json.dumps(audit))
    (out / "inputs.json").write_text(json.dumps(files))


if __name__ == "__main__":
    make(*sys.argv[1:])
