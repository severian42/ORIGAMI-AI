"""Recount saved runs without models or a prediction engine. Run with assertions enabled."""

from pathlib import Path
from itertools import permutations
from collections import Counter
import sys, hashlib, json
import numpy as np


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def read(p):
    return json.loads(p.read_text())


def paired(values):
    x = np.array(values).reshape(30, 2).mean(axis=1)
    rng = np.random.default_rng(6606)
    ci = np.percentile(rng.choice(x, (10000, len(x))).mean(axis=1), [2.5, 97.5])
    return np.round(100 * np.r_[x.mean(), ci], 2).tolist()


def observed(rows, k):
    return np.array([int(r["policies"][k]["witness"] is not None) for r in rows])


def validate(rows):
    stats = {}
    for row in rows:
        y = row["labels"]
        assert sum(a != b for a, b in y.values()) == 1
        for k, r in row["policies"].items():
            assert r["spent"] == len(r["steps"]) <= 2
            assert len({x["key"] for x in r["steps"]}) == r["spent"]
            for step in r["steps"]:
                assert step["observed"] == y[step["key"]]
            step = r["steps"][-1]
            found = step["observed"][0] != step["observed"][1]
            assert r["witness"] == (step["key"] if found else None)
            assert found or r["spent"] == 2
            count = stats.setdefault(k, Counter())
            count["spent"] += r["spent"]
            count["first"] += int(found and r["spent"] == 1)
            count["two"] += int(found)
            if found:
                p, t = step["probability"], step["observed"]
                count["both"] += int(step["prediction"] == t)
                count["ordered"] += int((p[0] - p[1]) * (t[0] - t[1]) > 0)
    return stats


def audit_adaptive(row):
    # Independently reconstruct the primary policy, including polarity, feedback and tie handling.
    p = row["panel"]
    weights = np.array([0.4, 0.15, 0.15, 0.25, 0.05])
    options = {}
    for x in p["options"]:
        z = np.array(x["features"])
        for v, (a, b, f, g, r, s) in zip(z, x["raw"]):
            assert np.allclose(
                v[:3], [(a - b) / 2, np.mean(f) - np.mean(g), sum(r) - sum(s)]
            )
        vals = z @ np.array(p["bank"])
        options[x["probe"]["key"]] = vals
    for step in row["policies"]["adaptive"]["steps"]:

        def criterion(key):
            d = np.abs(np.diff(options[key], axis=0)[0])
            return (
                -float(np.dot(weights, 1 - 2 / (1 + np.exp(np.minimum(100, d / 2))))),
                key,
            )

        k = min(options, key=criterion)
        assert k == step["key"]
        logits = options.pop(k)
        probs = 1 / (1 + np.exp(-logits.clip(-30, 30)))
        assert np.allclose(probs @ weights, step["probability"])
        for q, t in zip(probs, row["labels"][k]):
            weights *= q if t else 1 - q
        weights /= weights.sum()


def prior(root, model, rows):
    data = read(root / "data/transfer.json")
    run = read(root / "runs" / (model + "-audit.json"))
    assert digest(run["report"]) == run["digest"]
    orig = run["report"]["panels"]["transfer"]
    assert orig["inputs"] == digest(data)
    accepted = {
        digest(x["case"]): g > 0 and d != 0
        for x, g, d in zip(data, *orig["margins"]["orig"])
    }
    wrong = [x for x in rows if accepted[digest(x["case"])]]
    return dict(
        previous=len(wrong),
        veto={k: int(sum(observed(wrong, k))) for k in rows[0]["policies"]},
    )


def catalog(rows):
    changed = [x for x in rows if x["truth"]]
    assert len(rows) == 32 and len(changed) == 24

    def random_count(x):
        # Average exact budget across all 24 orders with the same bisection protocol.
        def found(order):
            credits = 10
            for k in order:
                a, b = 0, 31
                while a + 1 < b and credits:
                    mid = (a + b) // 2
                    credits -= 1
                    u, v = [mid >= vals[k] for vals in x["fixture"]["thresholds"]]
                    if u != v:
                        return 1
                    if u:
                        b = mid
                    else:
                        a = mid
            return 0

        return sum(found(order) for order in permutations(range(4))) / 24

    for x in rows:
        f = x["fixture"]

        def ans(k, v):
            return [v >= t[f["perm"][int(k)]] for t in f["thresholds"]]

        exhaustive = [
            [str(k), v] for k in range(4) for v in range(32) if len(set(ans(k, v))) == 2
        ]
        assert exhaustive == x["truth"] and len(exhaustive) <= 1
        for r in x["policies"].values():
            assert r["spent"] == len(r["steps"]) <= 10
            for step in r["steps"]:
                assert ans(step["axis"], step["point"]) == step["observed"]
            assert not r["witness"] or r["witness"] in exhaustive
    return dict(
        random=sum(map(random_count, changed)),
        policies={
            k: [
                int(observed(changed, k).sum()),
                sum(x["policies"][k]["spent"] for x in changed),
            ]
            for k in changed[0]["policies"]
        },
    )


def journal(rows):
    assert len(rows) == 48
    stats = Counter()
    mirrors = {}
    for r in rows:
        q = r["items"][r["slot"]]
        assert r["truth"] == {
            key: [r["before"][i] == 0, r["after"][i] == 0]
            for i, key in enumerate(r["items"])
        }
        for k, v in r["policies"].items():
            assert v["witness"] in (None, q)
            stats[k] += int(v["witness"] == q)
        assert q == r["structural"][0]
        a, b = r["forecasts"][q]["scores"]
        t = r["truth"][q][0]
        good = bool((a - b) * (1 if t else -1) > 0)
        stats["ordered"] += good
        stats["joint"] += int(good and r["policies"]["adaptive"]["witness"] == q)
        stats["both"] += int((a - 0.5) * (0.5 - b) > 0 and good)
        stats["name"] += int(t == r["structural"][1])
        mirrors.setdefault(q, []).append(good)
    assert len(mirrors) == 24 and all(len(v) == 2 for v in mirrors.values())
    stats["mirror"] = sum(all(v) for v in mirrors.values())
    return stats


def main(dest, prior_dir=None):
    if not __debug__:
        raise RuntimeError("Use normal assertion mode")
    root = Path(dest)
    for k in ["qwen", "smol"]:
        fit = root / (k + "-fit.json")
        d = read(root / (k + "-test.json"))
        assert d["fit"] == hashlib.sha256(fit.read_bytes()).hexdigest()
        f = read(fit)
        rival = f["choice"]
        allrows = d["events"]
        rows = [x for x in allrows if x["form"] == "other"]
        assert len(rows) == 60 and all(
            v == 2 for v in Counter(x["family"] for x in rows).values()
        )
        assert all(a["family"] == b["family"] for a, b in zip(rows[::2], rows[1::2]))
        assert len(allrows) == 120 and not {x["family"] for x in allrows} & {
            x["family"] for x in f["dev"]
        }
        for x in allrows:
            audit_adaptive(x)
            assert not x["absent"]["witness"] and not x["unknown"]["witness"]
            if x["form"] == "inverse":
                assert not any(v["witness"] for v in x["policies"].values())
        stats = validate(rows)
        a = observed(rows, "adaptive")
        p = d["public"]
        assert len(p["targets"]) == 48
        z = np.array(p["logits"])
        t = np.array(p["targets"])
        stress = read(root / (k + "-stress.json"))["rows"]
        for i in range(0, 120, 4):
            group = stress[i : i + 4]
            assert (
                len(
                    {digest([o["probe"] for o in x["panel"]["options"]]) for x in group}
                )
                == 1
            )
            assert (
                len(
                    {
                        next(q for q, v in x["labels"].items() if v[0] != v[1])
                        for x in group
                    }
                )
                == 4
            )
        clause = [r["clause"].index(r["cases"][r["slot"]]["key"]) for r in stress]
        result = dict(
            rival=rival,
            main=stats,
            percent=paired(a),
            advantage=paired(a - observed(rows, rival)),
            feedback=paired(a - observed(rows, "static")),
            checks_changed=sum(
                r["policies"]["adaptive"]["witness"]
                != r["policies"]["static"]["witness"]
                for r in rows
            ),
            outcome_accuracy=sum(
                int((v > 0.5) == t)
                for x in rows
                for s in x["policies"]["adaptive"]["steps"]
                for v, t in zip(s["probability"], s["observed"])
            ),
            copa=((z > 0) == t[:, None]).sum(axis=0).tolist(),
            copa_prior=(
                ((1 / (1 + np.exp(-z))) @ np.array([0.4, 0.15, 0.15, 0.25, 0.05]) > 0.5)
                == t
            )
            .sum()
            .item(),
            sql=catalog(d["sql"]),
            stress=validate(stress),
            clause_big=sum(i < 2 for i in clause),
            clause_small=sum(i >= 2 for i in clause),
            ledger=journal(read(root / (k + "-ledger.json"))["rows"]),
            times={
                s: d[s]
                for s in (
                    "setup",
                    "seconds",
                    "event_seconds",
                    "public_seconds",
                    "sql_seconds",
                )
            },
            work={
                s: sum(r["panel"]["work"][s] for r in allrows)
                for s in allrows[0]["panel"]["work"]
            },
            calibration=f["calibration"]["work"],
            dev=sum(r["seconds"] for r in f["dev"]),
        )
        if prior_dir:
            result["prior"] = prior(Path(prior_dir), k, rows)
        print(json.dumps({k: result}))


if __name__ == "__main__":
    main(*sys.argv[1:])
