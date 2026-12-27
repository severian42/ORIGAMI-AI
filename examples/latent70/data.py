"""Build two independent language skills with disjoint request and reference utterances."""

import re, json, random, sys, hashlib, unicodedata
from pathlib import Path


def norm(text):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", text).casefold())


def build(bank, clinc, old, prior, dest):
    import pyarrow.parquet as pq

    folder = Path(dest)
    folder.mkdir(parents=True, exist_ok=False)
    seen = set()
    for source in (Path(old), Path(prior)):
        if (
            not (source / "bank4.json").is_file()
            and not (source / "prior" / "bank4.json").is_file()
        ):
            raise ValueError("Incomplete prior exclusion list")
        for p in sorted(source.rglob("*.json")):
            v = json.loads(p.read_text())
            if not isinstance(v, list):
                continue
            for g in v:
                pairs = g["pairs"] + g["checks"] if type(g) == dict else g
                seen.update(norm(t) for pair in pairs for t in pair)
    rng = random.Random(70071)
    inputs = {}
    source_size = len(seen)
    evidence = {}
    split = {key: {} for key in ["teach", "dev", "test"]}
    for side, path, label, limit in [
        ("bank", bank, "label", 77),
        ("clinc", clinc, "intent", 150),
    ]:
        sets = []
        for group in ["train", "test"]:
            (f,) = Path(path).glob(group + "*.parquet")
            inputs[side + group] = hashlib.sha256(f.read_bytes()).hexdigest()
            by = {}
            for row in pq.read_table(f).to_pylist():
                text = " ".join(row["text"].split())
                k = norm(text)
                if len(text) > 180 or len(k) < 5 or k in seen or row[label] >= limit:
                    continue
                seen.add(k)
                by.setdefault(row[label], []).append(text)
            for v in by.values():
                rng.shuffle(v)
            sets.append(by)
        train, test = sets
        classes = [
            k
            for k in range(limit)
            if len(train.get(k, [])) >= 24 and len(test.get(k, [])) >= 8
        ]
        print(side, len(classes))
        if len(classes) < 56:
            raise ValueError("Need 56 eligible classes per task")
        rng.shuffle(classes)
        # No class IDs enter the fitter. The independent verifier sees positive pairs.
        pairs = [train[k][i : i + 2] for k in classes[:28] for i in range(0, 16, 2)]
        rng.shuffle(pairs)
        split["teach"][side] = pairs
        evidence[side] = {s: k for k in classes[:28] for s in train[k][:16]}
        for phase, a, b in [("dev", 0, 4), ("test", 4, 28)]:
            split[phase][side] = {}
            for stratum, start in [("new_pair", 0), ("new_intent", 28)]:
                chosen = classes[start + a : start + b]
                split[phase][side][stratum] = [
                    dict(id=k, ref=train[k][16:24], query=test[k][:8]) for k in chosen
                ]
    split["verify"] = evidence
    for name, data in split.items():
        (folder / (name + ".json")).write_text(json.dumps(data))
    (folder / "inputs.json").write_text(
        json.dumps(dict(exclusions=source_size, inputs=inputs))
    )


if __name__ == "__main__":
    build(*sys.argv[1:])
