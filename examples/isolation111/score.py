"""One locked evaluation, plus paired task-family uncertainty. Never refit."""

import argparse, time
from pathlib import Path
import numpy as np
from data import load, write, old, read_bank, paired, MODELS, verify_file
from fit import strength
from origami.nexus.model import file_hash
from origami.nexus.isolation import panel

PANELS = dict(history=88, changed=132, novel=128, intent=120)


def stats(b, y, full, m):
    keep = b * y > 0
    correct = m * y > 0
    opp = (~keep) & (full * y > 0)
    lost = keep & ~correct
    gained = ~keep & correct
    if np.any(gained & ~opp) or np.any(lost & (full * y > 0)):
        raise AssertionError("Off segment")
    n = int(gained.sum())
    k = int(lost.sum())
    pairs = int(correct.reshape(-1, 2).all(1).sum())
    return dict(
        n=len(b),
        correct=int(correct.sum()),
        pairs=pairs,
        fix=n,
        loss=k,
        ties=int((m == 0).sum()),
        opportunities=int(opp.sum()),
        utility=n - 2 * k,
        net=n - k,
        pass_transfer=bool(
            opp.any()
            and n >= 0.8 * opp.sum()
            and not k
            and pairs >= keep.reshape(-1, 2).all(1).sum()
        ),
    )


def compare(by_family):
    names = sorted(by_family)
    if len(names) != 18:
        raise ValueError("Wrong number of families")
    table = by_family[names[0]]
    arms = sorted(k for k in table if k not in ("paired", "primary", "inkling_scalar"))
    n = np.array([by_family[k]["primary"]["n"] for k in names])
    rng = np.random.default_rng(111)
    draws = rng.integers(0, len(n), (10000, len(n)))

    def sums(k):
        return np.array([by_family[z][k]["utility"] for z in names])

    def interval(k, other):
        diff = sums(k) - sums(other)
        estimates = diff[draws].sum(1) / n[draws].sum(1)
        return dict(
            candidate=k,
            control=other,
            points=int(diff.sum()),
            rate=float(diff.sum() / n.sum()),
            ci95=np.quantile(estimates, [0.025, 0.975]).tolist(),
        )

    rival = max(arms, key=lambda k: sums(k).sum())
    return [
        interval("primary", rival),
        interval("paired", "plain"),
        interval("paired", "shuffle"),
    ]


def score(source, fresh, policies, out):
    out.mkdir(mode=0o700)
    for k in ("bank", "changed", "novel", "intent"):
        verify_file(fresh / (k + ".json"), load(fresh / "inputs.lock"))
    result = {}
    for name in MODELS:
        path = policies / (name + ".json")
        verify_file(path, load(policies / "fit.lock"))
        f = load(path)
        rows, w, identity = old(source, name)
        read, meta = read_bank(fresh / name / "features.npz")
        if not (
            meta["bank"] == file_hash(fresh / "bank.json")
            and meta["model"] == identity == f["model"]
            and f["panel"] == file_hash(source / "extra/challenge.json")
            and [r.group for r in rows] == f["order"]
        ):
            raise ValueError("Wrong bank")
        summary = dict(runs=meta["runs"], width=len(w), fit_seconds=f["seconds"])
        raw = {}
        for key, count in PANELS.items():
            items = (
                rows
                if key == "history"
                else paired(load(fresh / (key + ".json")), read)
            )
            if len(items) != count:
                raise AssertionError(key)
            x, b, y, d = panel(items, w)
            raw[key + "_truth"] = y
            fam = np.repeat([g.skill for g in items], 2)
            raw[key + "_skills"] = fam
            for variant in (
                ("proposals", "guarded", "prior", "heldout")
                if key == "history"
                else ("proposals", "guarded")
            ):
                entry = summary.setdefault(variant, dict(families={}, times={}))
                table = entry[key] = {}
                for k, c in f[variant].items():
                    start = time.perf_counter()
                    a = strength(c, x, b, d) if isinstance(c, dict) else np.asarray(c)
                    m = b + a * d
                    entry["times"][k] = (
                        entry["times"].get(k, 0.0) + time.perf_counter() - start
                    )
                    raw[variant + "_" + key + "_" + k] = m
                    if not np.all((a >= 0) & (a <= 1)):
                        raise ValueError(k)
                    table[k] = stats(b, y, b + d, m)
                    if key in ("novel", "intent"):
                        for group in sorted(set(fam)):
                            ids = fam == group
                            entry["families"].setdefault(str(group), {})[k] = stats(
                                b[ids], y[ids], (b + d)[ids], m[ids]
                            )
                if key == "history" and variant in ("proposals", "guarded"):
                    entry["receipt"] = f[variant]["primary"]["receipt"]
                    entry["cost"] = {
                        k: {z: c[z] for z in ("old_lost", "fit_seconds") if z in c}
                        for k, c in f[variant].items()
                    }
                    observed = table["original"]
                    if (observed["fix"], observed["loss"]) != {
                        "inkling": (11, 7),
                        "qwen": (38, 48),
                    }[name]:
                        raise AssertionError("Wrong replay")
        for v in ("proposals", "guarded"):
            e = summary[v]
            e["contrast"] = compare(e["families"])
            for h in ("history", "changed", "novel", "intent"):
                print(
                    name,
                    v,
                    h,
                    "method:fixes/losses/pairs",
                    " ".join(
                        k
                        + ":"
                        + str(z["fix"])
                        + "/"
                        + str(z["loss"])
                        + "/"
                        + str(z["pairs"])
                        for k, z in e[h].items()
                    ),
                )
            print("unseen", e["contrast"])
        np.savez_compressed(out / (name + ".npz"), **raw)
        result[name] = summary
    write(out / "metrics.json", result)
    write(out / "results.lock", {p.name: file_hash(p) for p in out.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "fresh", "policies", "out"):
        parser.add_argument(arg, type=Path)
    score(**vars(parser.parse_args()))
