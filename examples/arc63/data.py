"""Build a local four-way split. Read only teach.json during adaptation."""

import argparse, hashlib, json, random, re, unicodedata
from pathlib import Path

BANK = [[(1, 24), (2, 3), (8, 35), (4, 60)], [(17, 31), (28, 53), (61, 71), (70, 74)]]
CLINC = [[(0, 9), (6, 7), (3, 17), (10, 11)], [(4, 5), (12, 2), (14, 13), (18, 19)]]


def key(s):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", s).casefold())


def make(bank, clinc, language, rte, out):
    import pyarrow.parquet as pq

    out.mkdir(parents=True, mode=0o700)
    digests = {}

    def read(tag, f):
        digests[tag] = hashlib.sha256(f.read_bytes()).hexdigest()
        return pq.read_table(f).to_pylist()

    rng = random.Random(631117)
    used = set()
    public = {}
    sealed = {}
    groups = []

    def collect(records, limit=185):
        r = {}
        for label, text in records:
            text = " ".join(text.split())
            k = key(text)
            if 4 <= len(k) and len(text) <= limit and k not in used:
                used.add(k)
                r.setdefault(label, []).append(text)
        for l in r.values():
            rng.shuffle(l)
        return r

    def add(name, t, u):
        def take(x, n):
            rows = list(zip(*x))[:n]
            if len(rows) != n:
                raise ValueError((name, n, len(rows)))
            return [list(p) for p in rows]

        tr = take(t, 26)
        public[name] = dict(teach=tr[:12], calibrate=tr[12:18], checks=tr[18:])
        sealed[name] = take(u, 20)

    for prefix, folder, y, blocks in [
        ("bank", bank, "label", BANK),
        ("clinc", clinc, "intent", CLINC),
    ]:
        buckets = []
        for part in ["train", "test"]:
            (file,) = folder.glob(part + "*.parquet")
            rows = read(prefix + part, file)
            buckets.append(collect((x[y], x["text"]) for x in rows))
        for i, stream in enumerate(blocks):
            groups.append([])
            for j, ids in enumerate(stream):
                if (i + j) % 2:
                    ids = ids[::-1]
                name = f"{prefix}{i}{j}"
                add(name, *[tuple(b[l] for l in ids) for b in buckets])
                groups[-1].append(name)

    def convert(n, x):
        if n == "paws":
            return x["label"], f"Same claim? {x['sentence1']} / {x['sentence2']}"
        if n == "wic":
            return (
                x["label"],
                f"Same sense of {x['word']}? {x['sentence1']} / {x['sentence2']}",
            )
        if n == "wino":
            return (
                int(x["answer"]) - 1,
                f"Fill the blank. {x['sentence']} Options {x['option1']} or {x['option2']}?",
            )
        return x["label"], f"Given {x['premise']} Does it follow? {x['hypothesis']}"

    groups.append(["paws", "wic", "wino", "rte"])
    for n in groups[-1]:
        buckets = []
        for part in ["train", "validation"]:
            f = (rte if n == "rte" else language) / f"{n}-{part}.parquet"
            d = collect((convert(n, x) for x in read(n + part, f)), 275)
            buckets.append((d[0], d[1]))
        add(n, *buckets)

    def artificial(n, external):
        pairs = []
        for j in range(20 if external else 26):
            a, b, c = rng.sample(
                [
                    "Bea",
                    "Joe",
                    "Liv",
                    "Ian",
                    "Lou",
                    "Max",
                    "Ray",
                    "Jon",
                    "Zed",
                    "Hal",
                    "Sue",
                    "Dan",
                ],
                3,
            )
            i = j + (300 if external else 121)
            if n == "owner":
                t = (
                    f"{b} took over file {i} from {a}. The owner is now "
                    if external
                    else f"{a} handed file {i} to {b}. Is it now with "
                )
                options = (b, a)
            elif n == "earlier":
                t = (
                    f"At stop {i}, {b} arrived after {a}. Was the first arrival "
                    if external
                    else f"At gate {i}, {a} came before {b}. Who was first? Was it "
                )
                options = (b, a)
            elif n == "project":
                t = (
                    f"Job {i}. {c} directs {b}, who directs {a}. Is the top supervisor "
                    if external
                    else f"Task {i}. {a} reports to {b}. {b} reports to {c}. Is the highest lead "
                )
                options = (c, b)
            else:
                t = (
                    f"Package {i} left {a} via {b} and reached {c}. Did it pass through "
                    if external
                    else f"Shipment {i} traveled from {a} to {b} to {c}. Was the middle point "
                )
                options = (a, b)
            pair = [t + v + "?" for v in options]
            for p in pair:
                if key(p) in used:
                    raise ValueError("Duplicate")
                used.add(key(p))
            pairs.append(pair)
        return tuple(zip(*pairs))

    groups.append(["owner", "earlier", "project", "route"])
    for n in groups[-1]:
        add(n, artificial(n, False), artificial(n, True))
    for name, obj in [
        ("teach", dict(groups=groups, lessons=public)),
        ("external", sealed),
        ("sources", digests),
    ]:
        (out / (name + ".json")).write_text(json.dumps(obj, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["bank", "clinc", "language", "rte", "out"]:
        p.add_argument(name, type=Path)
    make(**vars(p.parse_args()))
