"""Anonymous verified anchors and disjoint transfer / confirmation / retention texts."""

from pathlib import Path
import sys, random, json, hashlib, re, unicodedata


def norm(s):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).casefold())


def load(p):
    return json.loads(p.read_text())


def make(bank, clinc, old, prior, last, v71, out):
    import pyarrow.parquet as pq

    dest = Path(out)
    dest.mkdir(exist_ok=False)
    v = Path(v71)
    seen = set()

    def skip(obj):
        if isinstance(obj, str):
            seen.add(norm(obj))
        if isinstance(obj, list):
            for a in obj:
                skip(a)
        if isinstance(obj, dict):
            for a in obj.values():
                skip(a)

    for prev in [old, prior, last, v71]:
        for f in sorted(Path(prev).rglob("*.json")):
            skip(load(f))
    if len(seen) < 24500:
        raise ValueError("Missing earlier panels")
    r = random.Random(72951)
    source = load(v / "inputs.json")["inputs"]
    info = {"prior": len(seen), "sources": [], "origin": {}}
    plans = {
        k: {} for k in ("train", "dev", "confirm", "fresh", "learned", "old", "natural")
    }
    for group, path, col, limit in [
        ("left", bank, "label", 77),
        ("right", clinc, "intent", 150),
    ]:
        tr = {}
        te = {}
        for part, buffer in [("train", tr), ("test", te)]:
            (f,) = Path(path).glob(part + "*.parquet")
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            if sha not in source.values():
                raise ValueError("Unexpected input file")
            info["sources"].append(sha)
            for row in pq.read_table(f).to_pylist():
                text = " ".join(row["text"].split())
                z = norm(text)
                if z in seen or len(z) < 5 or len(text) > 180 or row[col] >= limit:
                    continue
                seen.add(z)
                buffer.setdefault(row[col], []).append(text)
            for entries in buffer.values():
                r.shuffle(entries)
        for field in [group] if group == "left" else ["right", "destination"]:
            for p in ("0", "1"):
                name = p + field
                ids = load(v / (p + "truth.json"))["topics"][field]
                for part, key in [("train", "train"), ("dev", "dev"), ("old", "test")]:
                    plans[part][name] = load(v / (p + key + ".json"))[field]
                for key in ("confirm", "fresh", "learned", "natural"):
                    plans[key][name] = []
                count = {}
                for i in ids:
                    x = tr[i]
                    y = te.get(i, [])
                    assert len(x) >= 4 and len(x) + len(y) >= 8
                    rest = y + x[4:]
                    count[str(i)] = min(4, len(y))
                    plans["confirm"][name].append(x[:2])
                    plans["learned"][name].append(x[2:4])
                    plans["fresh"][name].append(rest[:4])
                    plans["natural"][name].append(rest[4:20])
                info["origin"][name] = count
    used = set()
    for k, panel in plans.items():
        texts = [norm(t) for items in panel.values() for block in items for t in block]
        if len(set(texts)) != len(texts) or used.intersection(texts):
            raise ValueError("Overlap")
        used.update(texts)
        (dest / (k + ".json")).write_text(json.dumps(panel, sort_keys=True))
        print(k, len(texts))
    (dest / "inputs.json").write_text(json.dumps(info))


if __name__ == "__main__":
    make(*sys.argv[1:])
