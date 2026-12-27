"""Reserve new utterances and build two policy families. Keep truth with the scorer."""

import json, sys, random, re, unicodedata, hashlib
from pathlib import Path


def norm(text):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", text).casefold())


def read(f):
    return json.loads(f.read_text())


def reserve(bank, clinc, old, mid, last, prev, target):
    import pyarrow.parquet as pq

    target.mkdir(exist_ok=False)
    seen = set()

    def visit(o):
        if isinstance(o, str):
            seen.add(norm(o))
        if isinstance(o, list):
            for j in o:
                visit(j)
        if isinstance(o, dict):
            for j in o.values():
                visit(j)

    for path in [old, mid, last, prev / "sources/panel71", prev / "panels"]:
        for f in path.rglob("*.json"):
            visit(read(f))
    for f in [*list((prev / "transfer").glob("0*.json")), prev / "extra/extra.json"]:
        visit(read(f))
    if len(seen) < 30000:
        raise ValueError("Missing earlier exclusion sets")
    rng = random.Random(73099)
    manifest = dict(excluded=len(seen), sources=[], topics={})
    pools = {}
    for key, folder, col, maxc in [
        ("left", bank, "label", 77),
        ("right", clinc, "intent", 150),
    ]:
        table = {}
        for part in ["train", "test"]:
            (file,) = folder.glob(part + "*.parquet")
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if digest not in read(prev / "panels/inputs.json")["sources"]:
                raise ValueError("Unexpected corpus")
            manifest["sources"].append(digest)
            for row in pq.read_table(file).to_pylist():
                s = " ".join(row["text"].split())
                if (
                    len(s) > 180
                    or len(norm(s)) < 5
                    or norm(s) in seen
                    or row[col] >= maxc
                ):
                    continue
                seen.add(norm(s))
                table.setdefault(row[col], []).append(s)
        for v in table.values():
            rng.shuffle(v)
        ids = sorted(i for i, v in table.items() if len(v) >= 48)
        rng.shuffle(ids)
        for role, n, num in (
            [("left", 40, 48)]
            if key == "left"
            else [("outcome", 8, 72), ("right", 40, 48)]
        ):
            chosen = [i for i in ids if len(table[i]) >= num][:n]
            assert len(chosen) == n
            ids = [i for i in ids if i not in chosen]
            pools[role] = [table[i][:num] for i in chosen]
            manifest["topics"][role] = chosen
    for panel in "01":
        d = target / panel
        d.mkdir()
        for part, a, b in [
            ("skill", 0, 16),
            ("train", 16, 32),
            ("dev", 32, 35),
            ("confirm", 35, 38),
            ("new", 38, 43),
            ("practiced", 43, 46),
            ("protect", 46, 48),
        ]:
            items = {}
            for r, groups in pools.items():
                half = len(groups) // 2
                selected = groups[int(panel) * half : (1 + int(panel)) * half]
                shift = 24 if r == "outcome" else 0
                items[r] = [g[a + (shift if a else 0) : b + shift] for g in selected]
            (d / (part + ".json")).write_text(json.dumps(items))
        for world in "01":
            l, r = [[rng.sample(range(4), 4) for _ in range(5)] for _ in range(2)]
            y = rng.sample(range(4), 4)
            # Two unrelated balanced worlds, four pure reference items per side.
            truth = [
                [y[(l[i // 4][i % 4] + r[j // 4][j % 4]) % 4] for j in range(20)]
                for i in range(20)
            ]
            (d / (world + "-truth.json")).write_text(json.dumps(truth))
            groups = read(d / "train.json")
            taught = []
            for i in range(20):
                for j in range(20):
                    if i < 16 and j < 16 and (j // 4 - i // 4) % 4 in (0, 1):
                        continue
                    for k in range(4):
                        t = (k + 4 * ((j // 4 - i // 4) % 4)) % 16
                        taught.append(
                            [
                                g[t]
                                for g in (
                                    groups["left"][i],
                                    groups["right"][j],
                                    groups["outcome"][truth[i][j]],
                                )
                            ]
                        )
            assert len(taught) == 1088
            (d / (world + "-observed.json")).write_text(json.dumps(taught))
    (target / "manifest.json").write_text(json.dumps(manifest))
    print("Disjoint roles, 2 panels, 4 observation books", len(seen))


if __name__ == "__main__":
    reserve(*map(Path, sys.argv[1:]))
