"""BANKING77 data preparation and real decoder measurements. No online access."""

from pathlib import Path
import sys, json, hashlib, random, time
import numpy as np


def read(f):
    return json.loads(f.read_text())


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def normalize(s):
    return " ".join(s.casefold().split())


def prepare(source, root):
    import pyarrow.parquet as pq

    files = [next(source.glob(part + "*.parquet")) for part in ("train", "test")]
    train, test = [pq.read_table(f).to_pylist() for f in files]
    if (len(train), len(test)) != (10003, 3080):
        raise ValueError("Use BANKING77 parquet files")
    seen = {normalize(q["text"]) for q in test}
    groups = {k: [] for k in range(77)}
    for row in train:
        t = normalize(row["text"])
        if t in seen:
            continue
        seen.add(t)
        groups[row["label"]].append(row)
    parts = [[], [], [], test]
    rng = random.Random(8001)
    for vals in groups.values():
        rng.shuffle(vals)
        n = len(vals)
        for dest, items in zip(
            parts, [vals[: n // 2], vals[n // 2 : 4 * n // 5], vals[4 * n // 5 :]]
        ):
            dest.extend(items)
    for part in parts[:3]:
        rng.shuffle(part)
    root.mkdir(exist_ok=False)
    text = [r["text"].strip() for part in parts for r in part]
    (root / "inputs.json").write_text(json.dumps(text))
    for name, part in zip(["teach", "learn", "dev", "test"], parts):
        (root / (name + ".json")).write_text(
            json.dumps([int(r["label"]) for r in part])
        )
    info = dict(
        counts=list(map(len, parts)),
        train=digest(files[0]),
        test=digest(files[1]),
        messages=digest(root / "inputs.json"),
    )
    (root / "manifest.json").write_text(json.dumps(info, indent=2))
    print(info)


def measure(model, backend, root, dest):
    from origami import EvidenceSkill
    from origami.evolve.applicability75 import _features

    start = time.perf_counter()
    dest.mkdir(exist_ok=False)
    text = read(root / "inputs.json")
    if read(root / "manifest.json")["messages"] != digest(root / "inputs.json"):
        raise ValueError("Wrong inputs")
    log = {}
    with EvidenceSkill(
        str(model), backend=str(backend), labels=(" home", " store")
    ) as m:
        log["load"] = time.perf_counter() - start
        for name, transform in [
            ("original", lambda s: s),
            (
                "intent",
                lambda s: "Bank support ticket. "
                + s
                + "\nIdentify the customer problem and the service involved.",
            ),
        ]:
            t = time.perf_counter()
            v = [transform(q) for q in text]
            order = sorted(range(len(v)), key=lambda j: len(v[j]))
            before = m.tokens, m.positions
            buf = np.empty((len(text), m._axis.size * 5), "f")
            for i in range(0, len(order), 384):
                idx = order[i : i + 384]
                buf[idx] = _features(m, [v[j] for j in idx])
                if i % 3072 == 0:
                    print(name, i, round(time.perf_counter() - t, 2), flush=True)
            np.save(dest / (name + ".npy"), buf, allow_pickle=False)
            log[name] = dict(
                seconds=time.perf_counter() - t,
                tokens=m.tokens - before[0],
                positions=m.positions - before[1],
                sha256=digest(dest / (name + ".npy")),
            )
            print(name, log[name], flush=True)
        log["retries"] = m.retries
    (dest / "features.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*map(Path, sys.argv[2:]))
    else:
        measure(*sys.argv[2:4], *map(Path, sys.argv[4:]))
