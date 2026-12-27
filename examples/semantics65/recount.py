"""Recompute all scores from integer labels and continuous margins, without model imports."""

import sys, json, hashlib, random, statistics
from collections import Counter, defaultdict
from pathlib import Path
from data import fields


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def load(path):
    o = json.loads(path.read_text())
    if o["digest"] != digest(o["report"]):
        raise ValueError("Bad record")
    return o["report"]


def predict(g, d, margin=0):
    if abs(g) <= margin or (g > 0 and abs(d) <= margin):
        return "review"
    return "other" if g < 0 else "same" if d > 0 else "reversed"


def count(records, ids, g, d):
    c = Counter()
    groups = defaultdict(list)
    for i in ids:
        r = records[i]
        y = r["label"]
        z = predict(g[i], d[i])
        c["n"] += 1
        c["right"] += int(y == z)
        c[y] += 1
        c[y + "_" + z] += 1
        sure = predict(g[i], d[i], 0.20)
        if sure != "review":
            c["kept"] += 1
            c["safe_right"] += int(sure == y)
        if y != "other":
            c["equiv"] += 1
            c["scope_tp"] += int(g[i] > 0)
            c["oriented"] += int(
                (d[i] > 0 and y == "same") or (d[i] < 0 and y == "reversed")
            )
            c[r["form"] + "_oriented"] += int(
                (d[i] > 0 and y == "same") or (d[i] < 0 and y == "reversed")
            )
            groups[(r["family"], r["form"])].append((y, z, g[i], d[i]))
        else:
            c["other_calls"] += int(z != "other" and z != "review")
            c["false_matches"] += int(z == "same")
            c[r["form"] + "_correct"] += int(z == "other")
    for (family, form), p in groups.items():
        if len(p) != 2 or {x[0] for x in p} != {"same", "reversed"}:
            raise ValueError("Missing role control")
        c["pairs"] += 1
        c["pair_ok"] += int(all(y == z for y, z, _, _ in p))
        c["swaps"] += int({p[0][1], p[1][1]} == {"same", "reversed"})
        c["sign_flips"] += int(p[0][3] * p[1][3] < 0)
        c["algebra"] += int(
            abs(p[0][2] - p[1][2]) <= 1e-5 and abs(p[0][3] + p[1][3]) <= 1e-5
        )
    out = dict(c)
    classes = [k for k in ("same", "reversed", "other") if c[k]]
    out["balanced"] = statistics.mean(c[k + "_" + k] / c[k] for k in classes)
    return out


def compare(rows, models):
    outputs = {}
    sets = {
        "all": list(range(len(rows))),
        "familiar": [i for i, r in enumerate(rows) if r["family"] < 16],
        "new": [i for i, r in enumerate(rows) if r["family"] >= 22],
    }
    for name, panel in models.items():
        outputs[name] = {
            k: {
                method: count(rows, ids, *gd) for method, gd in panel["margins"].items()
            }
            for k, ids in sets.items()
        }
    fam = sorted(set(r["family"] for r in rows))
    by = [
        {
            k: statistics.mean(
                count(
                    rows,
                    [i for i, r in enumerate(rows) if r["family"] == f],
                    *p["margins"][k],
                )["balanced"]
                for p in models.values()
            )
            for k in models["qwen"]["margins"]
        }
        for f in fam
    ]
    for k in by[0]:
        diff = [b["orig"] - b[k] for b in by]
        rng = random.Random(65014)
        dist = sorted(sum(rng.choices(diff, k=len(by))) / len(by) for _ in range(10000))
        outputs.setdefault("paired", {})[k] = [
            100 * statistics.mean(diff),
            100 * dist[249],
            100 * dist[9749],
        ]
    return outputs


def external(rows, panel):
    gold = [r["label"] for r in rows]
    out = {}

    def record(k, pred):
        tp = sum(a and b for a, b in zip(gold, pred))
        tn = sum(not a and not b for a, b in zip(gold, pred))
        out[k] = dict(
            correct=tp + tn,
            n=len(gold),
            positive=sum(gold),
            tp=tp,
            tn=tn,
            balanced=0.5 * (tp / sum(gold) + tn / (len(gold) - sum(gold))),
        )

    for k, (g, d) in panel["margins"].items():
        record(k, [predict(a, b) == "same" for a, b in zip(g, d)])
    record("direct", [r[0][2] > 0 for r in panel["raw"]])
    record("negative", [False] * len(gold))
    return out


def main(data, root):
    data, root = Path(data), Path(root)
    records = {
        k: json.loads((data / (k + ".json")).read_text()) for k in ("transfer", "paws")
    }
    records["fields"] = fields()
    study = {}
    summary = {}
    for k in ("qwen", "smol"):
        fit = load(root / (k + "-fit.json"))
        audit = load(root / (k + "-audit.json"))
        assert audit["fit"] == digest(fit)
        panels = study[k] = audit["panels"]
        for key, p in panels.items():
            assert digest(records[key]) == p["inputs"] and p["n"] == len(records[key])
            for g, d in p["margins"].values():
                assert len(g) == len(d) == p["n"]
        summary[k] = dict(
            fields={
                a: count(records["fields"], range(24), *v)
                for a, v in panels["fields"]["margins"].items()
            },
            paws=external(records["paws"], panels["paws"]),
        )
        summary[k]["work"] = dict(
            fit=fit["costs"],
            setup=fit["setup"],
            fit_positions=fit["contract"]["positions"],
            test={a: [v["positions"], v["costs"]] for a, v in panels.items()},
        )
    summary.update(
        controlled=compare(
            records["transfer"], {k: v["transfer"] for k, v in study.items()}
        )
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:]), indent=2))
