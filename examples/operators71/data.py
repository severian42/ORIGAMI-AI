"""Build balanced policy grids from fresh utterances plus SuperGLUE WiC."""

import hashlib, json, random, re, sys, unicodedata
from pathlib import Path


def norm(s):
    return re.sub("[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).casefold())


def mark(row, j):
    s = row["sentence" + j]
    a, b = row["start" + j], row["end" + j]
    assert 0 <= a < b <= len(s)
    return s[:a] + " [" + s[a:b] + "] " + s[b:]


def build(bank, clinc, wic, old, prior, last, out):
    import pyarrow.parquet as pq

    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    rng = random.Random(71152)
    seen = set()

    def strings(v):
        if type(v) is str:
            seen.add(norm(v))
        if type(v) is list:
            for x in v:
                strings(x)
        if type(v) is dict:
            for x in v.values():
                strings(x)

    for root in [old, prior, last]:
        for f in sorted(Path(root).rglob("*.json")):
            strings(json.loads(f.read_text()))
    if len(seen) < 13000:
        raise ValueError("Incomplete prior exclusion lists")
    info = dict(exclusions=len(seen), inputs={})

    def read(f):
        info["inputs"][str(len(info["inputs"]))] = hashlib.sha256(
            f.read_bytes()
        ).hexdigest()
        return pq.read_table(f).to_pylist()

    def save(key, data):
        (out / (key + ".json")).write_text(json.dumps(data, sort_keys=True))

    data = {}
    for field, src, key, bound in [
        ("left", bank, "label", 77),
        ("right", clinc, "intent", 150),
    ]:
        values = []
        for split in ["train", "test"]:
            table = {}
            (f,) = Path(src).glob(split + "*.parquet")
            for row in read(f):
                s = " ".join(row["text"].split())
                k = norm(s)
                if k in seen or len(k) < 5 or len(s) > 180 or row[key] >= bound:
                    continue
                seen.add(k)
                table.setdefault(row[key], []).append(s)
            for v in table.values():
                rng.shuffle(v)
            values.append(table)
        tr, te = values
        classes = [
            i
            for i in range(bound)
            if len(tr.get(i, [])) >= 36 and len(te.get(i, [])) >= 8
        ]
        rng.shuffle(classes)
        if field == "right":
            extra = [i for i in classes if len(tr[i]) >= 60][:8]
            assert len(extra) == 8
            classes = [i for i in classes if i not in extra]
            data["destination"] = [
                dict(
                    id=i,
                    skill=tr[i][:40],
                    train=tr[i][40:56],
                    dev=tr[i][56:58],
                    test=te[i][:8],
                )
                for i in extra
            ]
        assert len(classes) >= 48
        data[field] = [
            dict(
                id=i,
                skill=tr[i][:16],
                train=tr[i][16:32],
                dev=tr[i][32:34],
                test=te[i][:8],
            )
            for i in classes[:48]
        ]
    for panel in (0, 1):
        p = {}
        for field in data:
            n = 4 if field == "destination" else 24
            p[field] = data[field][panel * n : panel * n + n]
        for split in ("skill", "train", "dev", "test"):
            save(str(panel) + split, {k: [r[split] for r in p[k]] for k in p})
        # Both worlds balance every single text. Their private category assignments differ.
        policies = []
        for w in range(2):
            policies.append(
                [
                    [[rng.sample(range(4), 4) for _ in range(6)] for _ in range(2)],
                    rng.sample(range(4), 4),
                ]
            )
        save(
            str(panel) + "truth",
            dict(topics={k: [r["id"] for r in p[k]] for k in p}, policies=policies),
        )
    # Validation labels are only used in the final scorer. Reserve complete words.
    train, test = [
        read(Path(wic) / ("wic-" + s + ".parquet")) for s in ["train", "validation"]
    ]
    used = {norm(t) for row in test for t in (row["sentence1"], row["sentence2"])}
    withheld = {norm(row["word"]) for row in test}
    train = [
        r
        for r in train
        if norm(r["word"]) not in withheld
        and norm(r["sentence1"]) not in used
        and norm(r["sentence2"]) not in used
    ]
    rng.shuffle(train)
    dev_words = set()
    for r in train:
        if len(dev_words) == 48:
            break
        dev_words.add(norm(r["word"]))
    dev = [r for r in train if norm(r["word"]) in dev_words]
    dev_text = {norm(d["sentence" + k]) for d in dev for k in ("1", "2")}
    train = [
        r
        for r in train
        if norm(r["word"]) not in dev_words
        and all(norm(r["sentence" + j]) not in dev_text for j in ("1", "2"))
    ]
    pairs = []
    texts = set()
    rest = []
    for r in train:
        a, b = mark(r, "1"), mark(r, "2")
        if (
            r["label"] == 1
            and len(pairs) < 256
            and not {norm(a), norm(b)} & texts
            and norm(a) != norm(b)
        ):
            pairs.append([a, b])
            texts.update([norm(a), norm(b)])
        else:
            rest.append(r)
    train = [
        r for r in rest if not {norm(r["sentence1"]), norm(r["sentence2"])} & texts
    ][:2048]
    assert len(pairs) == 256 and len(train) == 2048
    save("wicskill", pairs)
    for tag, part in [("train", train), ("dev", dev), ("test", test)]:
        save(
            "wic" + tag,
            [[mark(r, "1"), mark(r, "2"), r["word"], r["idx"]] for r in part],
        )
        save("wic" + tag + "-labels", [r["label"] for r in part])
        print(tag, len(part), len(set(norm(r["word"]) for r in part)))
    save("inputs", info)


if __name__ == "__main__":
    build(*sys.argv[1:])
