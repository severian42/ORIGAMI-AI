"""Optional shape discovery on deliberately unfamiliar scalar laws."""

import json, random, subprocess, sys, argparse, math
from pathlib import Path
from collections import Counter
import numpy as np
from systems import read, save, sha, SYMBOLS
from origami.evolve.identification import SystemModel


def generate():
    rng = random.Random(4001591)
    cases = []
    for kind in ("wave", "fraction", "irregular", "threshold"):
        for _ in range(12):
            maps = [[rng.uniform(0.04, 0.96) for _ in range(12)] for i in range(3)]
            cases.append(dict(kind=kind, initial=rng.random(), maps=maps))
    rng.shuffle(cases)
    return cases


def observe(case, w):
    x = case["initial"]
    for i in w:
        p = case["maps"][i]
        if case["kind"] == "wave":
            x = 0.5 + 0.38 * math.sin((2 + p[0] * 2.5) * x + 6 * p[1])
        elif case["kind"] == "fraction":
            u = x if p[1] > 0.5 else 1 - x
            x = 0.04 + 0.9 * u / (0.03 + 0.55 * p[0] + u)
        elif case["kind"] == "irregular":
            u = x * 11
            j = int(u)
            ease = (u - j) ** 2 * (3 - 2 * (u - j))
            x = p[j] + (p[j + 1] - p[j]) * ease
        else:
            x = 0.65 * p[int(x > p[2])] + 0.35 * x
    return x


def fit(path):
    path.mkdir(exist_ok=False)
    specs = generate()
    save(path / "fixtures.json", specs)
    with subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).with_name("observer.py"))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:

        def tell(x):
            child.stdin.write(json.dumps(x) + "\n")
            child.stdin.flush()

        try:
            for i, spec in enumerate(specs):
                seen = None
                for policy in ("auto", "expanded", "interp"):
                    tell(dict(policy=policy, budget=2400, seed=421))
                    total = 0
                    history = []
                    while True:
                        line = child.stdout.readline()
                        if not line:
                            raise RuntimeError("Worker failure")
                        v = json.loads(line)
                        if isinstance(v, dict):
                            break
                        w = tuple(SYMBOLS.index(a) for a in v)
                        total += 1 + len(w) // 5 + int(1 in w)
                        if total > 2400:
                            raise ValueError("Over budget")
                        y = observe(spec, w)
                        history.append((w, y))
                        tell(y)
                    if total != v["report"]["spent"]:
                        raise ValueError("Miscount")
                    if seen is not None and history != seen:
                        raise ArithmeticError("Different observations")
                    seen = history
                    save(path / f"{i}-{policy}.json", v)
        finally:
            child.stdin.close()
    save(path / "seal.json", {p.name: sha(p) for p in path.glob("*.json")})


def score(path):
    for f, h in read(path / "seal.json").items():
        if sha(path / f) != h:
            raise ValueError("Seal mismatch")
    results = []
    for i, s in enumerate(read(path / "fixtures.json")):
        rng = random.Random(i + 17084)
        w = [rng.choices(range(3), k=n) for n in (36, 64) for _ in range(128)]
        y = np.array([observe(s, z) for z in w])
        row = dict(kind=s["kind"], inputs=w, gold=y.tolist(), arms={})
        for name in ("auto", "expanded", "interp"):
            r = read(path / f"{i}-{name}.json")["report"]
            if set(map(tuple, w)).intersection(
                tuple(z["steps"]) for z in r["observations"]
            ):
                raise ValueError("Overlap")
            m = SystemModel(SYMBOLS, r)
            z = m.predict_many([[SYMBOLS[a] for a in q] for q in w])
            loss = (
                None
                if None in z
                else float(np.sqrt(((y - z) ** 2).mean()) / max(y.std(), 0.01))
            )
            row["arms"][name] = dict(
                accepted=m.accepted,
                answers=z,
                loss=loss,
                solved=loss is not None and loss <= 0.15,
                family=r["model"]["family"] if m.accepted else None,
            )
        results.append(row)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--recount", action="store_true")
    a = p.parse_args()
    if not a.recount:
        fit(a.path)
    r = score(a.path)
    save(a.out, r)
    for name in ("auto", "expanded", "interp"):
        print(
            name,
            sum(t["arms"][name]["solved"] for t in r),
            sum(t["arms"][name]["accepted"] for t in r),
            Counter(t["kind"] for t in r if t["arms"][name]["solved"]),
        )
