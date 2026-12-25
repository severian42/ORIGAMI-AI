"""Post-hoc lexical attribution for the crossed study. No directions, verbs or person list."""

from collections import Counter
import re, argparse
import numpy as np
from pathlib import Path
from data38 import read, write, TASKS
from origami.evolve.crossed import interaction, _direct, _target
from origami.evolve.contextual import _classify
from lock38 import panel


def words(text):
    return re.findall(r"\w+", text.casefold())


def arm(text, other, mode):
    body, query = text.rsplit("\n", 1)
    query2 = other.rsplit("\n", 1)[1]
    anchor = set(words(query)) - set(words(query2))
    foil = set(words(query2)) - set(words(query))
    seq = words(body)
    if mode == "position":
        return Counter(
            {"match": sum((j + 1) / len(seq) for j, v in enumerate(seq) if v in anchor)}
        )
    chunks = [words(s) for s in re.split(r"[.!?]", body) if words(s)]

    def last(tags):
        return next((v for v in reversed(chunks) if tags.intersection(v)), [])

    local = last(anchor)
    if mode == "join":
        link = set(local) - set(last(foil)) - anchor
        match = last(link)
        if match:
            local = match
    return Counter(local)


def features(rows, mode, columns=None):
    counts = []
    forms = ("x", "alt") if "alt" in rows[0] else ("x",)
    for i, r in enumerate(rows):
        for f in forms:
            for j, s in enumerate(r[f]):
                counts.append(arm(s, rows[i ^ 1][f][j], mode))
    if columns is None:
        columns = sorted({k for c in counts for k in c})
    values = np.array([[c[k] for k in columns] for c in counts], float)
    return _direct(values, len(forms)), columns


def compare(root, t):
    tr, train = panel(root, "q3", t, "teach")
    dr, dev = panel(root, "q3", t, "dev")
    choices = []
    for mode in ("position", "last", "join"):
        x, idx = features(tr, mode)
        weights = x.T @ np.linalg.solve(
            x @ x.T + 0.3 * np.eye(len(x)), 2.0 * _target(train) - 1
        )

        def pred(rows):
            return _classify(features(rows, mode, idx)[0] @ weights)

        choices.append((int((_target(dev) == pred(dr)).sum()), mode, weights, idx))
    hits, mode, weights, idx = max(choices, key=lambda c: c[0])
    results = dict(mode=mode, dev=hits)
    for s in ("verify", "protect", "test"):
        rows = read(root / "cases" / t / (s + ".json"))
        gold = np.array([y for k, y in read(root / "cases" / t / (s + ".truth"))[::2]])
        p = _classify(features(rows, mode, idx)[0] @ weights)
        results[s] = dict(
            correct=int((gold == p).sum()), n=len(p), ties=int((p < 0).sum())
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.out, {t: compare(a.root, t) for t in TASKS})
