"""Challenge scoring after sealing all proposals. No learner gets final feedback."""

from pathlib import Path
import argparse, random, math
import numpy as np
from systems import SYMBOLS, target, read, save, sha
from origami.evolve.identification import SystemModel

FAMILIES = ("finite", "affine", "nonlinear", "grid")


def minimal(s):
    # Partition refinement over the generator's reachable graph.
    a = s["labels"]
    while True:
        keys = [(a[i], *(a[m[i]] for m in s["maps"])) for i in range(len(a))]
        codes = list(dict.fromkeys(keys))
        if len(set(a)) == len(codes):
            return len(codes)
        a = [codes.index(k) for k in keys]


def equivalent(s, model):
    agenda = [(0, 0, ())]
    seen = set()
    for i, j, w in agenda:
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if s["labels"][i] != model["output"][j]:
            return dict(equal=False, witness=list(w))
        for a in range(3):
            agenda.append((s["maps"][a][i], model["next"][j][a], w + (a,)))
    return dict(equal=True, reachable=len(seen))


def score(root, out):
    seal = read(root / "seal.json")
    for name, h in seal.items():
        if sha(root / name) != h:
            raise ValueError("Lock mismatch")
    specs = read(root / "fixtures.json")
    groups = {}
    for i, s in enumerate(specs):
        rng = random.Random(4011764 + i if s["kind"] != "twin" else 4001)
        cases = [rng.choices(range(3), k=n) for n in (36, 64) for _ in range(128)]
        if len({tuple(w) for w in cases}) != 256:
            raise ValueError("Duplicate")
        gold = np.array([target(s, w) for w in cases])
        rows = [tuple(SYMBOLS[x] for x in w) for w in cases]
        result = dict(
            kind=s["kind"], n=s.get("n"), words=cases, gold=gold.tolist(), arms={}
        )
        if s["kind"] == "finite":
            result["minimal"] = minimal(s)
        final = set(map(tuple, cases))
        for filename in sorted(seal):
            if not filename.startswith(str(i) + "-"):
                continue
            _, noise, arm = Path(filename).stem.split("-")
            r = read(root / filename)["report"]
            if any(tuple(q["steps"]) in final for q in r["observations"]):
                raise ValueError("Test overlap")
            v = SystemModel(SYMBOLS, r)
            y = v.predict_many(rows)
            p = r["model"]
            loss = None
            good = False
            if p is not None and all(a is not None for a in y):
                if s["kind"] in ("finite", "grid", "glob", "twin"):
                    loss = float(np.mean(gold != y))
                    good = loss == 0
                else:
                    loss = float(
                        np.sqrt(np.mean((gold - y) ** 2)) / max(0.01, gold.std())
                    )
                    good = loss <= 0.15
            record = dict(
                accepted=v.accepted,
                solved=good,
                reason=r["reasons"],
                loss=loss,
                answers=y,
                seconds=r["seconds"],
                cost=r["spent"],
                calls=r["calls"],
                family=p["family"] if p else None,
                dim=p["dimension"] if p else None,
            )
            if s["kind"] == "finite" and p and p["family"] == "finite":
                record.update(equivalent(s, p))
            result["arms"].setdefault(noise, {})[arm] = record
        groups[str(i)] = result
    save(
        out, dict(seal=sha(root / "seal.json"), systems=groups, summary=summary(groups))
    )


def summary(groups):
    rng = np.random.default_rng(40441)
    systems = [g for g in groups.values() if g["kind"] in FAMILIES]
    systems.sort(key=lambda g: g["kind"])
    report = {}
    for noise in ("0", "1"):
        table = {}
        for name in sorted(systems[0]["arms"][noise]):
            items = [s["arms"][noise][name] for s in systems]

            def subset(rows):
                n = len(rows)
                return dict(
                    n=n,
                    solved=sum(x["solved"] for x in rows),
                    accepted=sum(x["accepted"] for x in rows),
                    calls=sum(x["calls"] for x in rows),
                    cost=sum(x["cost"] for x in rows),
                    seconds=sum(x["seconds"] for x in rows),
                )

            by = {
                k: subset([x for x, s in zip(items, systems) if s["kind"] == k])
                for k in FAMILIES
            }
            blocks = []
            for k in FAMILIES:
                effects = [
                    int(s["arms"][noise]["auto"]["solved"]) - int(x["solved"])
                    for x, s in zip(items, systems)
                    if s["kind"] == k
                ]
                blocks.append(rng.choice(effects, (10000, len(effects))).sum(1))
            ci = np.quantile(
                np.sum(blocks, axis=0) / len(systems), [0.025, 0.975]
            ).tolist()
            table[name] = dict(**subset(items), by=by, paired_delta_ci=ci)
        report[noise] = table
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    score(a.root, a.out)
