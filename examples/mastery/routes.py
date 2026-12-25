"""A visible structural prior for StepGame. No word for direction is parsed here."""

from collections import defaultdict, deque
import json, argparse, random
from pathlib import Path
import numpy as np
from corpus import fetch, orient, NAMES, pinned, write, digest, LETTER, read
from origami.evolve.composition import RelationSpace

# Arbitrary opaque response keys. The learner gets the reversal pairs, never this order.
KEYS = ("k", "e", "i", "c", "w", "g", "a", "t", "n")
INVERSE = dict(zip(KEYS, KEYS[::-1]))


def graph(row, lookup):
    """Use only question endpoints and sentence topology. Ties follow source order."""
    g = defaultdict(list)
    unknown = False
    for s in row["story"]:
        r = orient(s)
        if not r:
            continue
        u, v, text = r
        if text not in lookup:
            unknown = True
            continue
        k = lookup[text] * 2
        g[u].append((v, k))
        g[v].append((u, k + 1))
    a, b = LETTER.findall(row["question"])
    queue = deque([(a, ())])
    seen = {a}
    while queue:
        u, path = queue.popleft()
        if u == b:
            return path, unknown
        for v, edge in g[u]:
            if v not in seen:
                queue.append((v, path + (edge,)))
                seen.add(v)
    return (), unknown


def learn_code(raw, data):
    # The first available verified training example per requested outcome.
    # Index query addresses only. Read that example's label when requested.
    lookup = {s: i for i, s in enumerate(fetch(data, "text"))}
    taught = {}
    for i, y in fetch(data, "train"):
        taught[2 * i] = KEYS[y]
        taught[2 * i + 1] = KEYS[8 - y]
    available = {}
    for i, line in enumerate(pinned(raw, "train", False).open()):
        r = json.loads(line)
        if int(r["k_hop"]) != 2:
            continue
        path, _ = graph(r, lookup)
        if len(path) == 2 and all(e in taught for e in path):
            key = tuple(sorted(taught[e] for e in path))
            available.setdefault(key, (i, line))
    queried = []

    def verify(q):
        j, line = available[q]
        queried.append(j)
        return KEYS[NAMES.index(json.loads(line)["label"])]

    model = RelationSpace.compass(INVERSE).session()
    model.teach(verify, budget=3)
    return model, queried


def public(raw, data, out, download=False):
    if download:
        pinned(raw, "train", True)
    model, rows = learn_code(raw, data)
    if not model.resolved or model.remaining != 1:
        raise ValueError("No unique solution from the training file")
    write(
        out / "course.json",
        dict(rows=rows, trace=model.trace, inputs=digest(data / "manifest.json")),
    )
    lookup = {s: i for i, s in enumerate(fetch(data, "text"))}
    routes = []
    expected = []
    hop = []
    unknown = []
    for line in pinned(raw, "test", download).open():
        r = json.loads(line)
        path, miss = graph(r, lookup)
        routes.append(path)
        expected.append(NAMES.index(r["label"]))
        hop.append(int(r["k_hop"]))
        unknown.append(miss)
    width = max(map(len, routes))
    x = np.full((len(routes), width), -1, np.int16)
    for i, path in enumerate(routes):
        x[i, : len(path)] = path
    with (out / "public.npz").open("xb") as f:
        np.savez(f, x=x, y=expected, k=hop, unknown=unknown)
    write(
        out / "panels.json",
        dict(course=digest(out / "course.json"), public=digest(out / "public.npz")),
    )
    print(len(routes), width, int((x[:, 0] < 0).sum()), sum(unknown))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw", "data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    public(a.raw, a.data, a.out, a.download)
