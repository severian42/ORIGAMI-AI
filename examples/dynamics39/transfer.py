"""Independent interpreter for short transcripts, including guesses after abstention."""

from itertools import product
from pathlib import Path
import argparse, random
import numpy as np
from worlds import read, write, sha, other
from audit import stats


def matrices():
    ops = []
    for swap, u, v, a, b in product(
        (False, True), (-1, 1), (-1, 1), (-1, 0, 1), (-1, 0, 1)
    ):
        m = np.diag([u, v, 1])
        if swap:
            m = m[:, [1, 0, 2]]
        m[:2, 2] = [a, b]
        ops.append(m)
    return np.array(ops, dtype=np.int16)


def coordinates(spec, w):
    if spec["task"] != "other":
        return other(spec["task"], w)
    g = spec["generator"]
    point = [0, 0]
    for k in w[::-1] if g["reverse"] else w:
        swap, u, v, a, b = g["commands"][k]
        if swap:
            point.reverse()
        point = [point[0] * u + a, point[1] * v + b]
    return int(point[0] > 0)


def simulate(grid, word, ops):
    state = np.zeros((len(grid), 3), np.int16)
    state[:, -1] = 1
    for a, b in zip(word, word[::-1]):
        index = np.where(grid[:, 0], grid[:, 1 + b], grid[:, 1 + a])
        state = np.einsum("ijk,ik->ij", ops[index], state)
    return state[:, 0]


def replay(grid, ops, trial, kind, words):
    row = trial[kind]
    for v in row["trace"]:
        s = v["word"]
        if coordinates(trial, s) != v["label"]:
            raise ValueError("Corrupt response")
        grid = grid[(simulate(grid, s, ops) > 0) == v["label"]]
        if len(grid) != v["survivors"]:
            raise ValueError("Survivors changed")
    diff = None
    for n in range(6):
        for w in product(range(3), repeat=n):
            v = simulate(grid, w, ops)
            if np.any(v != v[0]):
                diff = w
                break
        if diff is not None:
            break
    if (diff is None) != row["identified"]:
        raise ValueError("Certificate disagreement")
    tie = 2 * sum(t["label"] for t in row["trace"]) > row["checks"]
    first = []
    ensemble = []
    for s in words:
        answers = simulate(grid, s, ops) > 0
        first.append(int(answers[0]))
        margin = 2 * int(answers.sum()) - len(answers)
        ensemble.append(int(tie if margin == 0 else margin > 0))
    return dict(first=first, majority=ensemble, witness=diff)


def test(root, out):
    out.mkdir(exist_ok=False)
    grid = np.indices((2, 72, 72, 72), dtype=np.uint8).reshape(4, -1).T.copy()
    ops = matrices()
    rng = random.Random(39776)
    for i in range(128):
        spec = read(root / "queries" / (str(i) + ".json"))
        words = [rng.choices(range(3), k=rng.randint(18, 36)) for _ in range(256)]
        y = [coordinates(spec, w) for w in words]
        row = dict(task=spec["task"], words=words, y=y)
        for kind in ("active", "random"):
            result = replay(grid, ops, spec, kind, words)
            if spec[kind]["identified"] and result["first"] != y:
                raise ArithmeticError("Failed long answer")
            row[kind] = result
        write(out / (str(i) + ".json"), row)
        if i % 16 == 15:
            print(i + 1, flush=True)
    write(out / "seal.json", {f.name: sha(f) for f in out.glob("*")})


def report(path):
    rng = np.random.default_rng(3983)
    results = {}
    rows = [read(path / (str(i) + ".json")) for i in range(128)]
    for task in ("route", "balance", "other"):
        scores = {}
        for arm in ("first", "majority"):
            a, b = [
                np.array(
                    [
                        np.mean(np.array(r[k][arm]) == r["y"])
                        for r in rows
                        if r["task"] == task
                    ]
                )
                for k in ("active", "random")
            ]
            scores[arm] = dict(
                active=float(a.mean()), random=float(b.mean()), gain=stats(a - b, rng)
            )
        results[task] = scores
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    test(a.root, a.out)
    write(a.root / "transfer.json", report(a.out))
