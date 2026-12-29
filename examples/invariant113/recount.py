"""Recount paired outcomes, family-cluster uncertainty, preservation and feasibility."""

from pathlib import Path
import sys, json
import numpy as np


def both(hit):
    return hit.reshape(-1, 2).all(1)


def total(x):
    return int(np.count_nonzero(x))


def diff(a, b):
    return dict(fixed=total(a & ~b), lost=total(b & ~a))


def interval(delta, groups):
    levels = np.unique(groups)
    assert len(levels) == 18
    shifts = np.array([sum(delta[groups == f]) for f in levels])
    draws = np.random.default_rng(113).choice(shifts, (10000, 18)).sum(1)
    return [int(sum(shifts)), *np.quantile(draws, [0.025, 0.975]).tolist()]


def count(raw, meta, fit):
    cells = raw["cell"]
    fam = raw["family"]
    n = len(cells)
    y = raw["y"]

    def hits(tag):
        return raw[tag] * y > 0

    def historical(tag):
        return raw["anchors_" + tag] * raw["old_y"] > 0

    def split(a, c):
        return a[:n][cells == c]

    def joint(a, kind="new"):
        return split(a, kind + "_a") & split(a, kind + "_b")

    def robust(a):
        return both(joint(a))

    def tally(a, c):
        z = split(a, c)
        return [total(z), total(both(z))]

    old = lambda z: split(z, "old")
    frozen, full, parent = map(hits, ("8_frozen", "8_full", "8_static"))
    union = frozen | full
    known = historical("8_frozen") | historical("8_full") | historical("8_static")
    levels = split(fam, "new_a")[::2]
    families = sorted(set(levels.tolist()))
    prim = hits("8_transfer")

    def by_family(a):
        return [total(robust(a)[levels == f]) for f in families]

    def result(tag):
        a = hits(tag)
        assert not (a & ~union).any() and not (frozen & full & ~a).any()
        keep = historical(tag)
        sub = joint(a)
        picked = np.isin(raw["order"], raw["selected_" + tag])
        rep = a[n:]
        oldloss = total(old((union | parent) & ~a))
        cost = meta["cost"][tag]
        return dict(
            robust=total(both(sub)),
            both=total(sub),
            breaks=total(split(a, "new_a") != split(a, "new_b")),
            familiar=tally(a, "familiar"),
            a=tally(a, "new_a"),
            b=tally(a, "new_b"),
            cold=total(both(joint(a, "cold"))),
            old=tally(a, "old"),
            old_lost=oldloss,
            anchor_lost=total(known & ~keep),
            old_vs_prior=diff(old(a), old(parent)),
            reviewed=[total(rep & picked), total(picked)],
            rest=[total(rep & ~picked), total(~picked)],
            repeat_change=diff(rep[picked], parent[n:][picked]),
            fixes=diff(
                a[:n][np.isin(cells, ["new_a", "new_b"])],
                parent[:n][np.isin(cells, ["new_a", "new_b"])],
            ),
            pair_change=diff(robust(a), robust(parent)),
            families=by_family(a),
            seconds=round(cost["total"], 5),
            reviews=cost["queries"],
        )

    arms = {
        tag[2:]: result(tag)
        for tag in meta["cost"]
        if tag.startswith("8_") and not tag.startswith("8_seed")
    }
    ranked = sorted(
        [m for m in arms if m != "transfer"], key=lambda m: (-arms[m]["robust"], m)
    )
    best = ranked[0]
    comparisons = {}
    for k in ("static", best, "augment", "active112", "no_penalty", "shuffled"):
        r = hits("8_" + k)
        comparisons[k] = dict(
            delta95=interval(robust(prim).astype(int) - robust(r).astype(int), levels),
            **diff(robust(prim), robust(r)),
        )
    primary = arms["transfer"]
    gain = all(
        comparisons[k]["delta95"][0] >= 2
        and comparisons[k]["delta95"][1] > 0
        and all(primary[c][0] >= arms[k][c][0] for c in ("a", "b"))
        for k in ("static", best)
    )
    preserved = primary["old_lost"] == primary["anchor_lost"] == 0
    audit = meta["audit"]
    if audit:
        for name, r in audit["across_views"].items():
            if name in families:
                assert (
                    r["candidate"] == primary["families"][families.index(name)]
                    and r["prior"] == arms["static"]["families"][families.index(name)]
                )
    matched = all(
        row["seconds"] <= 5 and row["reviews"] == 8
        for k, row in arms.items()
        if k not in ("frozen", "full", "static")
    )
    return dict(
        best=best,
        comparisons=comparisons,
        verified=bool(audit and audit["passed"]),
        robust_win=gain and preserved and matched,
        preserved=preserved,
        matched=matched,
        families=families,
        ceiling=total(robust(union)),
        reachable_new=total(robust(union) & ~robust(parent)),
        time=meta["runs"],
        support=dict(
            eligible=fit["eligible"],
            switches=fit["disagreements"],
            checked=fit["receipt"]["checked_views"],
            fit=fit["public_time"],
            preparation=fit["preparation"],
            single=meta["public_seconds"],
            qualification=meta["audit_seconds"],
        ),
        arms=arms,
        random=[
            total(robust(hits("8_" + k)))
            for k in ["random", *(f"seed{i}" for i in range(114, 123))]
        ],
        other={
            k: {
                name: result(k + "_" + name)
                for name in (
                    "transfer",
                    "active112",
                    "augment",
                    "uncertainty",
                    "variance",
                )
            }
            for k in ("4", "16")
        },
    )


def study(root, out):
    from inputs import load, write, verify_file, MODELS

    d = root / "results"
    pins = load(d / "results.lock")
    for p in pins:
        verify_file(d / p, pins)
    data = {}
    for name in MODELS:
        with np.load(d / (name + ".npz"), allow_pickle=False) as raw:
            data[name] = count(
                dict(raw),
                load(d / "metrics.json")[name],
                load(root / "policies" / (name + ".json")),
            )
    write(out, data)
    return data


def show(data):
    for name, d in data.items():
        print(name, "parent, active112, transfer, strongest, ceiling")
        print(
            [
                d["arms"][k]["robust"]
                for k in ("static", "active112", "transfer", d["best"])
            ],
            d["best"],
            d["ceiling"],
        )
        print(
            "transfer versus prior",
            d["comparisons"]["static"],
            "preserved",
            d["preserved"],
            "approved",
            d["verified"],
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(study(*map(Path, sys.argv[1:])))
    else:
        show(
            json.loads(
                (
                    Path(__file__).resolve().parents[2] / "benchmarks/invariant113.json"
                ).read_text()
            )
        )
