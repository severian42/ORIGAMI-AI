"""Independent checks using the original task files and recorded outputs.

Uses no preparer, routing function, model optimizer or benchmark scorer.
"""

from pathlib import Path
import argparse, json, re
from collections import defaultdict
import numpy as np
from origami.evolve import reciprocal_readout


def load(path):
    return json.loads(path.read_bytes())


def require(x):
    if not x:
        raise ValueError("Inconsistent measurements")


def check_public(raw, data, public):
    # Verify source labels, connectivity, edge orientation and shortest length.
    names = "lower-left below lower-right left overlap right upper-left above upper-right".split()
    label = {v: i for i, v in enumerate(names)}
    tokens = load(data / "text.json")
    letter = re.compile(r"(?<!\w)[A-Z](?!\w)")

    def edge(s):
        roles = list(dict.fromkeys(letter.findall(s)))
        if len(roles) != 2:
            return None
        parts = letter.split(s)
        key = parts[0] + "".join(
            ("A" if k == roles[0] else "B") + suffix
            for k, suffix in zip(letter.findall(s), parts[1:])
        )
        return roles[0], roles[1], key

    teaching = load(data / "train.json")
    dev = load(data / "dev.json")
    hold = load(data / "test.json")
    seen = defaultdict(set)
    with (raw / "train.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            if len(obj["story"]) != 1:
                continue
            item = edge(obj["story"][0])
            if item:
                a, b, k = item
                q = letter.findall(obj["question"])
                if q == [a, b]:
                    seen[k].add(label[obj["label"]])
                elif q == [b, a]:
                    seen[k].add(8 - label[obj["label"]])
    for i, y in teaching + dev + hold:
        require(seen[tokens[i]] == {y})
    require(len({tokens[i] for i, _ in teaching + dev + hold}) == 206)
    with np.load(public / "public.npz") as f:
        routes, y, k = f["x"], f["y"], f["k"]
    require(len(routes) == 100000)
    with (raw / "test.jsonl").open() as f:
        for row, path, truth, hop in zip(f, routes, y, k, strict=True):
            obj = json.loads(row)
            require(label[obj["label"]] == truth and int(obj["k_hop"]) == hop)
            a, b = letter.findall(obj["question"])
            links = defaultdict(set)
            steps = defaultdict(set)
            for text in obj["story"]:
                item = edge(text)
                if item:
                    u, v, t = item
                    links[u].add(v)
                    links[v].add(u)
                    steps[u, t, 0].add(v)
                    steps[v, t, 1].add(u)
            visited = {a}
            current = {a}
            distance = 0
            while current and b not in visited:
                current = {v for u in current for v in links[u]} - visited
                visited.update(current)
                distance += 1
            ids = path[path >= 0]
            require(len(ids) == (distance if b in visited else 0))
            if len(ids):
                current = {a}
                for token in ids:
                    current = {
                        v
                        for u in current
                        for v in steps[u, tokens[token // 2], token % 2]
                    }
                require(b in current)
    print(
        "Verified 206 templates and 100000 public path lengths, orientations and labels"
    )


def recount(data, arch, report, lock):
    result = load(report / "report.json")
    if lock is not None:
        indices, labels = np.array(load(data / "test.json")).T
        with np.load(lock / "locked.npz") as f:
            pred = dict(f)
    else:
        indices = np.array(load(data / "reserved.json"))
        prompts = load(data / "text.json")

        def direction(seq):
            x = sum(i % 3 - 1 for i in seq)
            y = sum(i // 3 - 1 for i in seq)
            return 4 + (x > 0) - (x < 0) + 3 * ((y > 0) - (y < 0))

        labels = np.array([direction(prompts[i]) for i in indices])
    with np.load(arch / "read.npz") as f:
        for key in f.files:
            if key != "base" and not key.endswith("/full"):
                continue
            z = f[key].reshape(-1, 2, 9)
            pooled = reciprocal_readout(z, list(reversed(range(9))))["classes"]
            direct = np.argmax(z, 2)
            direct[((z == z.max(2, keepdims=True)).sum(2) > 1)] = -1
            for name, p in (("pooled", pooled), ("full", direct)):
                tag = key.split("/")[0] + "#" + name
                s = result["stats"][tag]
                both = sum(
                    a == truth and b == 8 - truth
                    for (a, b), truth in zip(p[indices], labels)
                )
                if lock is not None:
                    require(np.array_equal(p.ravel(), pred[tag]))
                    require(both == s["test"][0])
                else:
                    require(both == s["both"])
    print("Recounted native and pooled pairs", arch.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--language-only", action="store_true")
    args = p.parse_args()
    d = args.root
    if args.raw:
        check_public(args.raw, d / "cases", d / "public")
    for tag in ("q3", "s3"):
        recount(d / "cases", d / tag, d / ("audit-" + tag), d / ("lock-" + tag))
        if not args.language_only:
            recount(d / "chains", d / ("c" + tag), d / ("audit-c" + tag), None)
