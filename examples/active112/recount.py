"""Aggregate-only review, including the task-family resampling calculation."""

from pathlib import Path
import argparse, json
import numpy as np
from score import FIELDS
from evidence import load, check, MODELS, verify_file

MAIN = "consequence"
MATCHED = ("uncertainty", "variance", "diversity", "random")


def utility(vals):
    a = np.asarray(vals)
    return a[..., 3] - 2 * a[..., 4]


def interval(table, groups, rival):
    delta = utility([table[MAIN][g] for g in groups]) - utility(
        [table[rival][g] for g in groups]
    )
    size = np.array([table[MAIN][g][0] for g in groups])
    rng = np.random.default_rng(112)
    draws = rng.integers(0, len(size), (10000, len(size)))
    dist = 100 * delta[draws].sum(1) / size[draws].sum(1)
    return dict(
        rival=rival,
        delta=int(delta.sum()),
        per100=float(100 * delta.sum() / size.sum()),
        bounds=np.quantile(dist, [0.025, 0.975]).tolist(),
    )


def pack(root):
    p = root / "results" / "metrics.json"
    verify_file(p, load(p.parent / "results.lock"))
    models = load(p)
    for name, m in models.items():
        m["audit"] = load(root / "verify.json")[name]
        m["runs"] = [
            {
                k: v[k]
                for k in (
                    "wall",
                    "seconds",
                    "tokens",
                    "reads",
                    "mlx_peak_gib",
                    "peak_swap_growth_gib",
                )
            }
            for v in m["runs"]
        ]
        m["curve"] = {}
        for budget, table in m.pop("budgets").items():
            m["curve"][budget] = {
                k: {
                    split: np.sum([t[g] for g in groups], axis=0).tolist()
                    for split, groups in m["cells"].items()
                }
                for k, t in table.items()
            }
            if budget == "8":
                m["by_family"] = table
        m["cost"] = m["cost"]["8"]
        m["protection"] = m["protection"]["8"]
        m.pop("seconds", None)
    return dict(fields=FIELDS, models=models)


def review(data, verbose=True):
    check(list(data["fields"]) == list(FIELDS) and set(data["models"]) == set(MODELS))
    out = {}
    for name, r in data["models"].items():
        table = r["by_family"]
        groups = sorted(r["cells"]["tasks"] + r["cells"]["language"])
        check(
            len(groups) == 18
            and len(r["cells"]["cold"]) == 8
            and len(r["cells"]["protected"]) == 11
        )
        check(r["pool"] == 432 and sum(s["reads"] for s in r["runs"]) == 1276)
        for budget, summary in r["curve"].items():
            for k, vals in summary.items():
                for split, a in vals.items():
                    n, h, p, f, l, prior, full, ties = a
                    check(
                        n
                        == dict(tasks=240, language=192, cold=192, protected=220)[split]
                    )
                    check(all(type(v) is int and 0 <= v <= n for v in a))
                    check(2 * p <= h <= p + n // 2 and h + ties <= n)
                    check(h == summary["frozen"][split][1] + f - l)
                    check(full == summary["full"][split][3] - f)
                    if budget == "8":
                        check(
                            a
                            == np.sum(
                                [table[k][g] for g in r["cells"][split]], axis=0
                            ).tolist()
                        )
        m = {k: np.sum([a[g] for g in groups], axis=0) for k, a in table.items()}
        rival = max(sorted(MATCHED), key=lambda k: utility(m[k]))
        best = max(
            sorted(k for k in table if k != MAIN and not k.startswith("seed")),
            key=lambda k: utility(m[k]),
        )
        intervals = [
            interval(table, groups, k)
            for k in [
                rival,
                best,
                "static",
                "plain",
                "rotated",
                "same_queries_no_shield",
            ]
        ]
        out[name] = intervals
        if verbose:
            print(name, "queries", r["cost"][MAIN]["queries"], "passed", r["passed"])
            print(
                "eligible, cold and protected. Each row gives fixes/losses, prior losses on protected, historical losses"
            )
            for k in sorted(m):
                if k.startswith("seed"):
                    continue
                t = r["curve"]["8"][k]
                print(
                    k,
                    *[f"{z[3]}/{z[4]}" for z in (m[k], t["cold"], t["protected"])],
                    t["protected"][5],
                    r["protection"][k],
                )
            print("comparisons", intervals[:3])
            print("review curve")
            for size in ("0", "4", "8", "16", "32"):
                t = r["curve"][size][MAIN]
                print(
                    size,
                    np.add(t["tasks"], t["language"]).tolist(),
                    t["cold"],
                    t["protected"],
                )
            print(
                "random average utility",
                np.mean(
                    [utility(m[k]) for k in m if k == "random" or k.startswith("seed")]
                ),
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.study:
        data = pack(a.study)
        data["comparisons"] = review(data)
        with a.out.open("x") as f:
            json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
    else:
        data = load(Path(__file__).resolve().parents[2] / "benchmarks/active112.json")
        check(review(data) == data["comparisons"])
