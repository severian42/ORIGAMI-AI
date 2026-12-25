"""Recount the study with independent product minimization and a second interpreter."""

from collections import Counter
from pathlib import Path
import argparse, math, fnmatch
import numpy as np
from systems import read, sha, SYMBOLS, response
from score import FAMILIES, summary


def minimum_pair(s, p):
    # Refine the disjoint union to behavioral equivalence, no path bound.
    n = len(s["labels"])
    transitions = list(zip(*s["maps"]))
    labels = s["labels"][:]
    if p:
        transitions.extend([tuple(t + n for t in u) for u in p["next"]])
        labels.extend(p["output"])
    for _ in range(len(labels) + 1):
        old = labels
        sig = [
            (old[j], tuple(old[a] for a in row)) for j, row in enumerate(transitions)
        ]
        options = sorted(set(sig))
        labels = [options.index(k) for k in sig]
        if len(set(old)) == len(set(labels)):
            break
    return len(set(labels[:n])), (labels[0] == labels[n] if p else None)


def walk(m, seq):
    if m["family"] == "finite":
        j = 0
        for v in seq:
            j = m["next"][j][v]
        return m["output"][j]
    if m["family"] == "grid":
        g = m["program"]
        v = np.array([0, 0, 1])
        for i in seq if g["direction"] == "forward" else seq[::-1]:
            v = g["operators"][str(i)] @ v
        return int(v[0] > 0)
    x = m["initial"]
    for i in seq:
        terms = [1] + x
        if m["degree"] == 2:
            terms.extend(a * b for j, a in enumerate(x) for b in x[j:])
        x = (np.array(terms) @ m["maps"][i]).tolist()
        if not np.isfinite(x).all() or max(map(abs, x)) > 1e7:
            return None
    return float(np.dot(m["read"], [1] + x))


def independent(s, w):
    k = s["kind"]
    if k == "glob":
        return int(fnmatch.fnmatchcase("".join(SYMBOLS[a] for a in w), s["pattern"]))
    if k == "twin":
        return int((w[-1] == 1) != (s["delayed"] and len(w) > 32))
    if k == "finite":
        z = 0
        for a in w:
            z = s["maps"][a][z]
        return s["labels"][z]
    if k == "grid":
        z = [0, 0]
        for t in w[::-1] if s["reverse"] else w:
            j, u, v, a, b = s["ops"][t]
            z = [z[j] * u + a, z[1 - j] * v + b]
        return int(z[0] > 0)
    z = np.zeros(s["n"])
    for i in w:
        op = s["ops"][i]
        if k == "affine":
            z = np.array(op[0]) @ z + op[1]
        else:
            a, b, c = zip(*op)
            z = a + np.array(b) @ z + np.array(c) @ z**2
    return z[0]


def verify(root):
    source = root / "blind"
    lock = source / "seal.json"
    data = read(root / "results.json")
    assert sha(lock) == data["seal"]
    for f, h in read(lock).items():
        assert sha(source / f) == h
    specs = read(source / "fixtures.json")
    sys = {}
    counts = Counter()
    for i, s in enumerate(specs):
        row = data["systems"][str(i)]
        sys[str(i)] = row
        cases = row["words"]
        assert len(cases) == 256
        assert [len(w) for w in cases] == [36] * 128 + [64] * 128
        panel = set(map(tuple, cases))
        gold = np.array([independent(s, w) for w in cases])
        np.testing.assert_allclose(gold, row["gold"], atol=1e-10)
        for noise, arms in row["arms"].items():
            for name, arm in arms.items():
                r = read(source / f"{i}-{noise}-{name}.json")["report"]
                counts["fits"] += 1
                repetitions = Counter()
                spent = 0
                discovery = set()
                for item in r["observations"]:
                    w = tuple(item["steps"])
                    assert w not in panel
                    if item["stage"] in ("pilot", "discovery"):
                        discovery.add(w)
                    else:
                        assert w not in discovery and repetitions[w] == 0
                    fee = 1 + int(1 in w) + len(w) // 5
                    spent += fee
                    assert fee == item["cost"]
                    assert item["value"] == response(
                        s, w, int(noise), i, repetitions[w]
                    )
                    repetitions[w] += 1
                counts["observations"] += len(r["observations"])
                assert len(r["observations"]) == r["calls"] == arm["calls"]
                assert spent == r["spent"] == arm["cost"] <= 2400
                model = r["model"]
                assert (model is not None) == arm["accepted"] == r["accepted"]
                if model is None:
                    assert not arm["solved"] and arm["answers"] == [None] * 256
                    continue
                assert r["verification"]["passed"] and r["protected"]["passed"]
                if s["kind"] == "finite" and model["family"] == "finite":
                    n, equal = minimum_pair(s, model)
                    assert n == row["minimal"] and equal == arm["equal"]
                    if name == "auto":
                        counts["union_equivalent"] += int(equal)
                if name == "auto":
                    out = [walk(model, w) for w in cases]
                    np.testing.assert_allclose(out, arm["answers"], atol=1e-8)
                    counts["auto_predictions"] += len(out)
                y = arm["answers"]
                if None in y:
                    assert not arm["solved"]
                else:
                    risk = (
                        np.mean(gold != y)
                        if r["binary"]
                        else np.sqrt(np.mean((gold - y) ** 2)) / max(0.01, gold.std())
                    )
                    assert abs(arm["loss"] - risk) < 1e-8
                    assert arm["solved"] == bool(risk <= (0 if r["binary"] else 0.15))
    assert summary(sys) == data["summary"]
    print(root, dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    verify(p.parse_args().folder)
