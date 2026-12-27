"""The codebook is private to the task generator, never passed to a learner."""

from pathlib import Path
import numpy as np
from capture import read


def layout(root, panel, world, part):
    # Rows represent one left topic and columns one right topic in a 4 by 4 grid.
    # Every row and column contains all four outcomes, with exactly repeated utterances.
    perms, dest = read(root, str(panel) + "truth")["policies"][world]
    shifts = {"train": [2, 3, 4, 5], "dev": [1], "test": [0]}[part]
    times = {"train": 4, "dev": 2, "test": 8}[part]
    n = times * len(shifts)
    rows = []
    for group in range(6):
        for block, shift in enumerate(shifts):
            other = (group + shift) % 6
            for repeat in range(times):
                t = block * times + repeat
                for i in range(4):
                    for j in range(4):
                        a = perms[0][group][i]
                        b = perms[1][other][j]
                        y = dest[(a + b) % 4]
                        rows.append(
                            (
                                (4 * group + i) * n + t,
                                (4 * other + j) * n + t,
                                y * n + t,
                                t,
                                y,
                            )
                        )
    order = np.array(rows)
    grid = order[:, 4].reshape(-1, 4, 4)
    assert all(
        (
            np.sort(grid, axis=k)
            == np.arange(4).reshape((1, 4, 1) if k == 1 else (1, 1, 4))
        ).all()
        for k in [1, 2]
    )
    return order.T


def load(path, name, part):
    with np.load(path / (name + "_" + part + ".npz"), allow_pickle=False) as f:
        return f["z"], f["raw"]


def bundle(root, path, tag, part):
    if tag == "wic":
        z, raw = load(path, "wic", part)
        # Unrelated destinations are opaque endpoint descriptions. No word ID enters the fit.
        dest, _ = load(path, "0destination", part)
        out = dest.reshape(4, -1, z.shape[1])[:2]
        rows = len(z) // 2
        i = np.arange(rows) % out.shape[1]
        return dict(
            x=z[::2],
            z=z[1::2],
            raw1=raw[::2],
            raw2=raw[1::2],
            keys=out[:, i].transpose(1, 0, 2),
        )
    p, w = map(int, tag)
    j, k, _, t, _ = layout(root, p, w, part)
    l, lr = load(path, str(p) + "left", part)
    r, rr = load(path, str(p) + "right", part)
    dest, _ = load(path, str(p) + "destination", part)
    return dict(
        x=l[j],
        z=r[k],
        raw1=lr[j],
        raw2=rr[k],
        keys=dest.reshape(4, -1, l.shape[1])[:, t].transpose(1, 0, 2),
    )


def labels(root, tag, part):
    if tag == "wic":
        return np.array(read(root, "wic" + part + "-labels"))
    return layout(root, *map(int, tag), part)[4]


def triples(root, tag):
    if tag == "wic":
        sentences = read(root, "wictrain")
        y = labels(root, tag, "train")
        dest = read(root, "0train")["destination"]
        return [
            (a, b, dest[d][i % 16])
            for i, ((a, b, *_), d) in enumerate(zip(sentences, y))
        ]
    data = read(root, tag[0] + "train")
    arrays = [sum(data[k], []) for k in ["left", "right", "destination"]]
    return [
        tuple(a[i] for a, i in zip(arrays, idx))
        for idx in layout(root, *map(int, tag), "train")[:3].T
    ]


def check(root):
    for p in range(2):
        for w in range(2):
            tag = str(p) + str(w)
            edges = []
            for part, count in [("train", 16), ("dev", 2), ("test", 8)]:
                i, j, _, _, y = layout(root, p, w, part)
                edges.append(set(zip(i // count, j // count)))
                for v in (i, j):
                    for k in np.unique(v):
                        assert sorted(y[v == k]) == list(range(4))
            assert len(set.union(*edges)) == sum(map(len, edges)) == 576
            assert len(set(triples(root, tag))) == 1536
    w = triples(root, "wic")
    print("WiC rows, distinct", len(w), len(set(w)))
    assert len(w) == len(set(w))
    print("Passed 4 task books, full per-text balance and disjoint combinations")


if __name__ == "__main__":
    import sys

    check(Path(sys.argv[1]))
