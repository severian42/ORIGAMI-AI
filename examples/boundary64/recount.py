"""Independent streaming recount from answers. No ORIGAMI or model imports."""

from collections import Counter
from pathlib import Path
import sys, json, hashlib, random


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    obj = json.loads(path.read_text())
    assert digest(obj["report"]) == obj["sha256"]
    return obj["report"]


def count(a, s, h):
    x = h["outputs"][a]
    p, y, m = x["predictions"], h["labels"], x["trials"]
    assert len(p) == len(y) == 4 and len(m) == 3
    assert all(len(r) == 256 and set(r) <= {0, 1} for r in p + y + m)
    c = Counter()
    for j, (rec, ev) in enumerate(zip(s["records"], h["events"], strict=True)):
        k = ev["kind"]
        r = rec.get(a, dict(kind="wording", action="preserve"))
        c["events"] += 1
        c["correct_kind"] += int(r["kind"] == k)
        c["true_" + k] += 1
        c[k + "_" + r["kind"]] += 1
        c[r["action"]] += 1
        if a != "preserve":
            assert (
                len(set(r["probes"])) == r["probe_count"] == 24
                and r["check_count"] == 16
            )
            assert r["changed"] == sum(r["effects"])
            assert r["estimated"] == sum(r["support"])
            c["ambiguous"] += int(r["versions"] > 1)
            c["detected"] += int(r["changed"] > 0)
            c["agreement"] += sum(
                ev["groups"][i] == ev["groups"][l]
                for i, ids in enumerate(r["peers"])
                for l in ids
            )
            c["neighbors"] += sum(map(len, r["peers"]))
            on = [i for i, t in enumerate(r["support"]) if t]
            oracle = "wording"
            if on:
                z = sum(
                    ev["groups"][i] == ev["groups"][l] and not flag
                    for i in on
                    for l, flag in enumerate(r["support"])
                ) / (3 * len(on))
                oracle = (
                    "rule" if z <= 0.16 else "exception" if z >= 0.32 else "uncertain"
                )
            c["oracle_neighbors"] += int(oracle == k)
            ok = (
                r["kind"] in ("rule", "exception")
                and r["false_changes"] == 0
                and r["gain"] > 0
            )
            assert ok == (r["action"] == "commit")
            assert r["affected"] == (0 if k == "wording" else 4)
            c["veto_nonpositive"] += int(k != "wording" and r["gain"] <= 0)
            c["veto_scope"] += int(r["false_changes"] > 0)
        for i in range(256):
            actual = p[j][i] ^ p[j + 1][i]
            flip = y[j][i] ^ y[j + 1][i]
            assert actual == int(r["action"] == "commit") * m[j][i]
            if i >= 64:
                continue
            if k != "wording":
                c["positives" if flip else "negatives"] += 1
                c["tp" if flip else "fp"] += actual
                c["pre_tp" if flip else "pre_fp"] += m[j][i]
            if not flip and p[j][i] == y[j][i]:
                c["stable"] += 1
                c["lost"] += actual
                if any(y[l][i] != y[l + 1][i] for l in range(j)):
                    c["prior_edits"] += 1
                    c["prior_lost"] += actual
            if flip:
                c["changed_correct"] += int(p[j + 1][i] == y[j + 1][i])
    for i in range(64):
        c["n"] += 1
        base = p[0][i] == y[0][i]
        c["source"] += base
        c["frozen"] += int(p[0][i] == y[-1][i])
        c["changed_policy"] += int(y[0][i] != y[-1][i])
        if base and all(a[i] == y[0][i] for a in y):
            c["protected"] += 1
            c["ever_lost"] += int(any(a[i] != y[0][i] for a in p))
        for j in range(4):
            c["version" + str(j)] += p[j][i] == y[j][i]
        for off, title in enumerate(("final", "latest", "reordered", "aliases")):
            t = i + 64 * off
            c[title] += p[-1][t] == y[-1][t]
            c[title + "_base"] += p[0][t] == y[0][t]
            c[title + "_scope"] += (p[0][t] ^ p[-1][t]) == (y[0][t] ^ y[-1][t])
            c[title + "_ungated"] += (p[0][t] ^ m[0][t] ^ m[1][t] ^ m[2][t]) == y[-1][t]
            if t != i and base and all(row[i] == y[0][i] for row in y):
                c[title + "_drift"] += int(p[0][t] != y[0][t])
                c[title + "_lost"] += int(p[-1][t] != y[0][t])
                c[title + "_false_edit"] += int(
                    p[0][t] == y[0][t] and p[-1][t] != y[0][t]
                )
    t = s["cost"]
    c["fit_seconds"] = (
        t["text_fit"] + t[a]
        if a == "text"
        else t["native_fit"] + (0 if a == "preserve" else t["native_views"]) + t[a]
    )
    if a in ("tree", "same_queries", "dense", "kernel", "single", "scrambled"):
        c["fit_seconds"] += t["adaptive"]
    c["audit_seconds"] = x["seconds"] + (0 if a == "text" else h["shared"])
    c["over_budget"] = int(c["fit_seconds"] > 30)
    return c


def summarize(c):
    d = dict(c)
    for key in ("", "pre_"):
        d[key + "balanced"] = round(
            0.5 * (c[key + "tp"] / c["positives"] + 1 - c[key + "fp"] / c["negatives"]),
            6,
        )
    return d


def bootstrap(d):
    rng = random.Random(64107)
    scores = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
    return [round(x * 100, 2) for x in (sum(d) / len(d), scores[249], scores[9749])]


def recount(root):
    results = {}
    per = {}
    for name in ("qwen", "smol"):
        f = read(root / (name + ".json"))
        h = read(root / (name + "-audit.json"))
        assert digest(f) == h["fit"]
        assert len(h["rows"]) == len(f["streams"]) == 12
        a = {
            k: [count(k, s, r) for s, r in zip(f["streams"], h["rows"], strict=True)]
            for k in h["rows"][0]["outputs"]
        }
        per[name] = a
        groups = {
            "all": lambda r: True,
            "bank": lambda r: r["family"] == "bank",
            "clinc": lambda r: r["family"] == "clinc",
            "order": lambda r: r["directional"],
            "plain": lambda r: not r["directional"],
        }
        results[name] = {
            g: {
                k: summarize(
                    sum((c for c, r in zip(seq, h["rows"]) if accept(r)), Counter())
                )
                for k, seq in a.items()
            }
            for g, accept in groups.items()
        }
        results[name]["work"] = {
            key: sum(r[key] for r in h["rows"])
            for key in ("fit_positions", "audit_positions")
        }
        results[name]["work"].update(
            init=f["init"], total=f["total"], versions=f["versions"]
        )
    for cluster in ("qwen", "smol", "paired"):
        units = list(per.values()) if cluster == "paired" else [per[cluster]]
        results[cluster + "_deltas"] = {
            k: {
                metric: bootstrap(
                    [
                        sum(
                            (a["adaptive"][i][metric] - a[k][i][metric]) / n
                            for a in units
                        )
                        / len(units)
                        for i in range(12)
                    ]
                )
                for metric, n in [("final", 64), ("correct_kind", 3), ("aliases", 64)]
            }
            for k in units[0]
        }
    return results


if __name__ == "__main__":
    print(json.dumps(recount(Path(sys.argv[1])), indent=2))
